import os

# Prevent BLAS internal thread oversubscription when we parallelize across cores explicitly
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import sys
import json
import time
import ctypes
import platform
from concurrent.futures import ThreadPoolExecutor

try:
    import numpy as np
    _HAS_NUMPY = True
except ImportError:
    np = None
    _HAS_NUMPY = False


def get_effective_cores():
    """
    Returns the number of logical CPU cores accessible to this process,
    respecting OS process affinity masks on both Windows and Linux.
    """
    try:
        if hasattr(os, "sched_getaffinity"):
            return max(1, len(os.sched_getaffinity(0)))
        if os.name == "nt":
            from ctypes import wintypes
            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            k32.GetCurrentProcess.restype = wintypes.HANDLE
            k32.GetProcessAffinityMask.argtypes = [
                wintypes.HANDLE,
                ctypes.POINTER(ctypes.c_size_t),
                ctypes.POINTER(ctypes.c_size_t),
            ]
            k32.GetProcessAffinityMask.restype = wintypes.BOOL
            pmask = ctypes.c_size_t()
            smask = ctypes.c_size_t()
            if k32.GetProcessAffinityMask(k32.GetCurrentProcess(), ctypes.byref(pmask), ctypes.byref(smask)):
                cnt = pmask.value.bit_count() if hasattr(int, "bit_count") else bin(pmask.value).count("1")
                if cnt >= 1:
                    return cnt
    except Exception:
        pass
    return max(1, os.cpu_count() or 1)


def get_memory_gb():
    """
    Fetches (total_ram_gb, available_ram_gb) using standard library calls
    across Windows and Linux without requiring third-party packages.
    """
    try:
        if os.name == "nt":
            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(stat)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))
            total_gb = stat.ullTotalPhys / (1024 ** 3)
            avail_gb = stat.ullAvailPhys / (1024 ** 3)
            return round(total_gb, 2), round(avail_gb, 2)
        elif os.path.exists("/proc/meminfo"):
            mem = {}
            with open("/proc/meminfo", "r", encoding="utf-8") as f:
                for line in f:
                    parts = line.split(":")
                    if len(parts) == 2:
                        mem[parts[0].strip()] = int(parts[1].strip().split()[0])
            total_gb = mem.get("MemTotal", 4 * 1024 * 1024) / (1024 ** 2)
            avail_gb = mem.get("MemAvailable", mem.get("MemFree", 2 * 1024 * 1024)) / (1024 ** 2)
            return round(total_gb, 2), round(avail_gb, 2)
    except Exception:
        pass
    return 4.0, 2.0


def measure_cpu_throughput(duration=0.1):
    """
    Runs a single-thread scalar floating-point loop for `duration` seconds
    to measure baseline single-core Python interpreter MOPS (retained for
    legacy-formula ablation comparison).
    """
    t0 = time.perf_counter()
    ops = 0
    acc = 1.000001
    while (time.perf_counter() - t0) < duration:
        for _ in range(5000):
            acc = (acc * 1.000003) + 0.000001
        ops += 5000
    elapsed = max(0.001, time.perf_counter() - t0)
    mops = (ops / elapsed) / 1e6
    return round(mops, 2)


def measure_memory_bandwidth_gbps():
    """
    Measures sustained memory-copy bandwidth (GB/s) over a ~4 MB buffer.
    """
    buf_bytes = 4 * 1024 * 1024
    if _HAS_NUMPY:
        src = np.ones(buf_bytes // 8, dtype=np.float64)
        dst = np.empty_like(src)
        t0 = time.perf_counter()
        iters = 0
        while (time.perf_counter() - t0) < 0.06:
            np.copyto(dst, src)
            iters += 1
        dt = max(0.001, time.perf_counter() - t0)
        return round((iters * buf_bytes) / (dt * (1024 ** 3)), 2)

    src = bytearray(buf_bytes)
    t0 = time.perf_counter()
    iters = 0
    while (time.perf_counter() - t0) < 0.06:
        _ = src[:]
        iters += 1
    dt = max(0.001, time.perf_counter() - t0)
    return round((iters * buf_bytes) / (dt * (1024 ** 3)), 2)


def measure_sustained_mflops(cores, duration=0.3):
    """
    Measures sustained multi-core floating-point training throughput (MFLOPS)
    across all `cores` accessible threads using a dense MLP forward/backward
    kernel. Unlike short single-core loops or raw core counts, this directly
    captures P-core/E-core asymmetry, SMT scaling, and active system load.
    """
    if _HAS_NUMPY:
        n_rows = 8192
        d_in, d_hid = 32, 32
        rng = np.random.default_rng(12345)
        X = rng.standard_normal((n_rows, d_in), dtype=np.float64)
        W1 = rng.standard_normal((d_in, d_hid), dtype=np.float64) * 0.1
        W2 = rng.standard_normal((d_hid, 1), dtype=np.float64) * 0.1
        chunks = np.array_split(X, cores)
        # FLOPs per full pass: fwd (2*N*d_in*d_hid + 2*N*d_hid) + bwd (~4*N*d_in*d_hid)
        flops_per_pass = 6.0 * n_rows * d_in * d_hid

        def _worker_kernel(xc):
            h = np.maximum(0.0, xc @ W1)
            out = h @ W2
            dh = out @ W2.T
            dh[h <= 0.0] = 0.0
            _ = xc.T @ dh
            return float(out[0, 0])

        t0 = time.perf_counter()
        passes = 0
        with ThreadPoolExecutor(max_workers=cores) as ex:
            while (time.perf_counter() - t0) < duration:
                list(ex.map(_worker_kernel, chunks))
                passes += 1
        dt = max(0.001, time.perf_counter() - t0)
        mflops = (passes * flops_per_pass) / (dt * 1e6)
        return round(mflops, 2), round(dt, 4)

    # Pure-Python fallback scaled by accessible cores
    def _py_kernel(_):
        acc = 1.0001
        for _ in range(10000):
            acc = (acc * 1.000003) + 0.000001
        return 20000.0

    t0 = time.perf_counter()
    total_flops = 0.0
    with ThreadPoolExecutor(max_workers=cores) as ex:
        while (time.perf_counter() - t0) < duration:
            total_flops += sum(ex.map(_py_kernel, range(cores)))
    dt = max(0.001, time.perf_counter() - t0)
    return round(total_flops / (dt * 1e6), 2), round(dt, 4)


def collect_system_specs(duration=None, emit_stdout=True):
    """
    Gathers accessible logical CPU cores, physical RAM capacity (used as an
    admission/shard-cap constraint), single-core scalar MOPS, memory bandwidth,
    and sustained multi-core ML training throughput (MFLOPS).

    Calibrated capability score `spec_score` equals sustained multi-core
    MFLOPS so dataset allocations match empirically measured compute speed.
    """
    if duration is None:
        try:
            duration = float(os.environ.get("GRIDAPP_BENCH_DURATION", "0.3"))
        except ValueError:
            duration = 0.3

    cores = get_effective_cores()
    total_ram_gb, avail_ram_gb = get_memory_gb()
    cpu_mops = measure_cpu_throughput(duration=0.1)
    mem_bw_gbps = measure_memory_bandwidth_gbps()
    sustained_mflops, bench_dt = measure_sustained_mflops(cores, duration=duration)

    # Calibrated capability score: directly proportional to sustained multi-core compute
    spec_score = round(max(1.0, sustained_mflops), 2)
    # Legacy formula retained strictly for ablation comparison
    legacy_spec_score = round(max(1.0, (cores * 2.5) + (avail_ram_gb * 1.5) + (cpu_mops * 0.5)), 2)

    specs = {
        "status": "ONLINE",
        "cores": cores,
        "total_ram_gb": total_ram_gb,
        "avail_ram_gb": avail_ram_gb,
        "cpu_mops": cpu_mops,
        "sustained_mflops": sustained_mflops,
        "mem_bw_gbps": mem_bw_gbps,
        "spec_score": spec_score,
        "legacy_spec_score": legacy_spec_score,
        "bench_duration_s": bench_dt,
        "os": f"{platform.system()} {platform.release()} ({platform.machine()})",
        "python": platform.python_version(),
    }
    if emit_stdout:
        print(f"HANDSHAKE_SPECS:{json.dumps(specs)}")
    return specs


if __name__ == "__main__":
    dur = None
    if len(sys.argv) > 1:
        try:
            dur = float(sys.argv[1])
        except ValueError:
            dur = None
    collect_system_specs(duration=dur, emit_stdout=True)
