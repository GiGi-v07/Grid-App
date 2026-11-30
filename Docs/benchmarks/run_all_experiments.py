"""
Reproducible Empirical Benchmark Suite for GridApp & AITrainer.
Writes verified raw measurements and summary statistics (Mean, SD, 95% CI,
paired t-test p-values) to Docs/benchmarks/results.json.
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import sys
import json
import math
import time
import uuid
import socket
import ctypes
import winreg
import platform
import tempfile
import threading
import subprocess
import numpy as np

BENCH_DIR = os.path.dirname(os.path.abspath(__file__))
DOCS_DIR = os.path.dirname(BENCH_DIR)
ROOT_DIR = os.path.dirname(DOCS_DIR)
sys.path.insert(0, ROOT_DIR)
sys.path.insert(0, BENCH_DIR)

import GridApp
import Handshake
import ai_script
import AITrainer
import datasets


# ==============================================================================
# STATISTICAL UTILITIES (Pure Python + math, zero SciPy dependency)
# ==============================================================================

def _betacf(a, b, x):
    max_iter = 200
    eps = 3.0e-12
    fpmin = 1.0e-30
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        del_val = d * c
        h *= del_val
        if abs(del_val - 1.0) < eps:
            break
    return h


def _betainc(a, b, x):
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
        + a * math.log(x) + b * math.log(1.0 - x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def paired_ttest_p(a_vals, b_vals):
    """Exact two-sided paired Student's t-test p-value."""
    diffs = np.asarray(a_vals, dtype=np.float64) - np.asarray(b_vals, dtype=np.float64)
    n = len(diffs)
    if n < 2:
        return 1.0
    sd = float(np.std(diffs, ddof=1))
    if sd == 0.0:
        return 0.0 if float(np.mean(diffs)) != 0.0 else 1.0
    t_stat = abs(float(np.mean(diffs)) / (sd / math.sqrt(n)))
    df = n - 1
    x = df / (df + t_stat * t_stat)
    return float(_betainc(0.5 * df, 0.5, x))


_T_CRIT_95 = {
    1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365,
    8: 2.306, 9: 2.262, 10: 2.228, 14: 2.145, 19: 2.093, 29: 2.045,
}


def summarize(vals):
    arr = np.asarray(vals, dtype=np.float64)
    n = len(arr)
    mean = float(np.mean(arr))
    sd = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    t_crit = _T_CRIT_95.get(n - 1, 1.96)
    ci95 = t_crit * (sd / math.sqrt(n)) if n > 1 else 0.0
    cv_pct = (sd / mean * 100.0) if mean != 0.0 else 0.0
    return {
        "n": int(n),
        "mean": round(mean, 4),
        "sd": round(sd, 4),
        "ci95": round(ci95, 4),
        "cv_pct": round(cv_pct, 2),
        "min": round(float(np.min(arr)), 4),
        "max": round(float(np.max(arr)), 4),
    }


def pearson_r(x, y):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    xm, ym = x - np.mean(x), y - np.mean(y)
    denom = math.sqrt(float(np.sum(xm ** 2) * np.sum(ym ** 2)))
    return float(np.sum(xm * ym) / denom) if denom > 0 else 0.0


def spearman_rho(x, y):
    def _rank(v):
        order = np.argsort(v, kind="mergesort")
        ranks = np.empty_like(order, dtype=np.float64)
        ranks[order] = np.arange(len(v), dtype=np.float64)
        return ranks
    return pearson_r(_rank(x), _rank(y))


def get_machine_metadata():
    cpu_name = "Unknown CPU"
    mfg, prod = "Unknown", "Unknown"
    try:
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as k:
            cpu_name = winreg.QueryValueEx(k, "ProcessorNameString")[0].strip()
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\BIOS") as k:
            mfg = winreg.QueryValueEx(k, "SystemManufacturer")[0].strip()
            prod = winreg.QueryValueEx(k, "SystemProductName")[0].strip()
    except Exception:
        pass
    total_ram, avail_ram = Handshake.get_memory_gb()
    return {
        "manufacturer": mfg,
        "model": prod,
        "cpu": cpu_name,
        "logical_cores": os.cpu_count(),
        "total_ram_gb": total_ram,
        "avail_ram_gb": avail_ram,
        "os": platform.platform(),
        "python": platform.python_version(),
        "numpy": np.__version__,
    }


def _set_proc_affinity(proc_pid, core_count, start_core=0):
    """Pins a child Windows process handle to contiguous cores `[start_core, start_core + core_count)`."""
    from ctypes import wintypes
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    PROCESS_SET_INFORMATION = 0x0200
    PROCESS_QUERY_INFORMATION = 0x0400
    k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    k32.OpenProcess.restype = wintypes.HANDLE
    k32.SetProcessAffinityMask.argtypes = [wintypes.HANDLE, ctypes.c_size_t]
    k32.SetProcessAffinityMask.restype = wintypes.BOOL
    k32.CloseHandle.argtypes = [wintypes.HANDLE]

    h = k32.OpenProcess(PROCESS_SET_INFORMATION | PROCESS_QUERY_INFORMATION, False, proc_pid)
    if not h:
        raise OSError(f"OpenProcess failed for PID {proc_pid}")
    try:
        mask = ((1 << int(core_count)) - 1) << int(start_core)
        ok = k32.SetProcessAffinityMask(h, mask)
        if not ok:
            raise OSError(f"SetProcessAffinityMask failed for PID {proc_pid}")
    finally:
        k32.CloseHandle(h)


def _spawn_pinned_worker(port, core_count, max_concurrent=1, auth_key=None, start_core=0):
    """Spawns a real GridApp.py worker process pinned to `core_count` logical cores from `start_core`."""
    env = os.environ.copy()
    if auth_key:
        env["GRIDAPP_AUTH_KEY"] = auth_key
    else:
        env.pop("GRIDAPP_AUTH_KEY", None)

    proc = subprocess.Popen(
        [sys.executable, os.path.join(ROOT_DIR, "GridApp.py"), "--worker", str(port), str(max_concurrent)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        env=env,
    )
    _set_proc_affinity(proc.pid, core_count, start_core=start_core)

    # Wait until XML-RPC ping succeeds
    proxy = GridApp.make_worker_proxy(f"127.0.0.1:{port}", timeout=5.0)
    for _ in range(50):
        try:
            if proxy.ping().get("status") == "OK":
                return proc
        except Exception:
            time.sleep(0.05)
    proc.terminate()
    raise RuntimeError(f"Worker on port {port} failed to start")


def _probe_worker_specs(endpoint, auth_key=None):
    """Executes real Handshake.py over XML-RPC on a live worker endpoint."""
    proxy = GridApp.make_worker_proxy(endpoint, timeout=30.0)
    job_id = f"hs_{uuid.uuid4().hex[:8]}"
    GridApp.upload_file_in_chunks(
        proxy, os.path.join(ROOT_DIR, "Handshake.py"), "temp_handshake.py",
        job_id=job_id, job_name="Handshake", auth_secret=auth_key, quiet=True,
    )
    if auth_key:
        tok = GridApp.compute_hmac_token(auth_key, "execute_job", "temp_handshake.py", job_id)
        resp = proxy.execute_job("temp_handshake.py", job_id, tok)
    else:
        resp = proxy.execute_job("temp_handshake.py", job_id)
    for line in resp.splitlines():
        if line.startswith("HANDSHAKE_SPECS:"):
            return json.loads(line[len("HANDSHAKE_SPECS:"):])
    raise RuntimeError(f"Missing HANDSHAKE_SPECS from {endpoint}")


# ==============================================================================
# SUITE 1: HANDSHAKE RELIABILITY, SUSTAINED LOAD, & THROUGHPUT CORRELATION
# ==============================================================================

def run_suite1_handshake():
    print("[Suite 1] Running Handshake reliability & affinity throughput correlation...")
    # 1a. Duration & Idle vs. Background CPU Load stability (n=20 probes each)
    durations = [0.05, 0.1, 0.3, 0.5]
    stability = {"idle": {}, "under_load": {}}

    for dur in durations:
        scores = []
        latencies = []
        for _ in range(20):
            t0 = time.perf_counter()
            sp = Handshake.collect_system_specs(duration=dur, emit_stdout=False)
            latencies.append((time.perf_counter() - t0) * 1000.0)
            scores.append(sp["spec_score"])
        stability["idle"][str(dur)] = {
            "spec_score": summarize(scores),
            "latency_ms": summarize(latencies),
        }

    # Start 4-thread CPU background stressor process for load comparison
    load_code = "import time\nt0=time.time()\nwhile time.time()-t0<45:\n x=1.0\n for _ in range(50000): x=x*1.000001+0.1\n"
    stressor_procs = [subprocess.Popen([sys.executable, "-c", load_code]) for _ in range(4)]
    time.sleep(0.3)
    try:
        for dur in [0.1, 0.3]:
            scores = []
            latencies = []
            for _ in range(20):
                t0 = time.perf_counter()
                sp = Handshake.collect_system_specs(duration=dur, emit_stdout=False)
                latencies.append((time.perf_counter() - t0) * 1000.0)
                scores.append(sp["spec_score"])
            stability["under_load"][str(dur)] = {
                "spec_score": summarize(scores),
                "latency_ms": summarize(latencies),
            }
    finally:
        for p in stressor_procs:
            p.terminate()
            p.wait(timeout=3)

    # 1b. Cross-core affinity correlation: actual MLP training throughput vs Handshake scores
    X_mlp, y_mlp, _ = datasets.make_nonlinear_mlp_dataset(n_total=12000, n_features=10, seed=42)
    tmp_ds = os.path.join(BENCH_DIR, "_tmp_suite1_mlp.txt")
    datasets.write_csv_dataset(tmp_ds, X_mlp, y_mlp)

    worker_script = (
        "import os, sys, json, time\n"
        f"sys.path.insert(0, {repr(ROOT_DIR)})\n"
        "import Handshake, ai_script\n"
        "sp = Handshake.collect_system_specs(duration=0.3, emit_stdout=False)\n"
        f"X, y = ai_script.load_data({repr(tmp_ds)})\n"
        "_, _, _, _, dt = ai_script.train_model_array(X, y, learning_rate=0.2, epochs=80, model_type='mlp', cores=sp['cores'])\n"
        "samples_per_sec = (len(y) * 80) / max(1e-6, dt)\n"
        "print(json.dumps({'specs': sp, 'train_s': round(dt, 4), 'samples_per_sec': round(samples_per_sec, 1)}))\n"
    )

    core_levels = [1, 2, 4, 8, 12, 16]
    affinity_rows = []
    try:
        for c in core_levels:
            trials = []
            for _ in range(5):
                proc = subprocess.Popen(
                    [sys.executable, "-c", "import time; time.sleep(0.08)\n" + worker_script],
                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                )
                _set_proc_affinity(proc.pid, c)
                out, err = proc.communicate(timeout=30)
                data = json.loads(out.strip().splitlines()[-1])
                trials.append(data)
            affinity_rows.append({
                "cores": c,
                "avail_ram_gb": summarize([t["specs"]["avail_ram_gb"] for t in trials]),
                "sustained_mflops": summarize([t["specs"]["sustained_mflops"] for t in trials]),
                "cpu_mops_1t": summarize([t["specs"]["cpu_mops"] for t in trials]),
                "legacy_score": summarize([t["specs"]["legacy_spec_score"] for t in trials]),
                "actual_samples_per_sec": summarize([t["samples_per_sec"] for t in trials]),
                "train_s": summarize([t["train_s"] for t in trials]),
            })
    finally:
        if os.path.exists(tmp_ds):
            os.remove(tmp_ds)

    actual_tp = [r["actual_samples_per_sec"]["mean"] for r in affinity_rows]
    predictors = {
        "cores_only": [r["cores"] for r in affinity_rows],
        "legacy_formula": [r["legacy_score"]["mean"] for r in affinity_rows],
        "short_1t_mops": [r["cpu_mops_1t"]["mean"] for r in affinity_rows],
        "calibrated_mflops": [r["sustained_mflops"]["mean"] for r in affinity_rows],
    }
    correlations = {}
    for name, vals in predictors.items():
        r_val = pearson_r(vals, actual_tp)
        rho_val = spearman_rho(vals, actual_tp)
        correlations[name] = {"pearson_r": round(r_val, 4), "r2": round(r_val ** 2, 4), "spearman_rho": round(rho_val, 4)}

    # Coefficient sensitivity sweep over legacy linear formula S = alpha*C + beta*M + gamma*P
    grid_r2 = []
    for alpha in [0.5, 1.0, 2.5, 5.0]:
        for beta in [0.0, 1.5, 3.0]:
            for gamma in [0.0, 0.5, 2.0]:
                scores_g = [
                    max(1.0, alpha * r["cores"] + beta * r["avail_ram_gb"]["mean"] + gamma * r["cpu_mops_1t"]["mean"])
                    for r in affinity_rows
                ]
                r_g = pearson_r(scores_g, actual_tp)
                grid_r2.append({"alpha": alpha, "beta": beta, "gamma": gamma, "r2": round(r_g ** 2, 4)})
    grid_sorted = sorted(grid_r2, key=lambda d: d["r2"])
    coeff_sensitivity = {
        "num_combos": len(grid_r2),
        "min_r2": grid_sorted[0]["r2"],
        "max_r2": grid_sorted[-1]["r2"],
        "worst_combo": grid_sorted[0],
        "best_combo": grid_sorted[-1],
        "legacy_2.5_1.5_0.5_r2": correlations["legacy_formula"]["r2"],
    }

    return {
        "stability": stability,
        "affinity_scaling": affinity_rows,
        "correlations": correlations,
        "coefficient_sensitivity": coeff_sensitivity,
    }


# ==============================================================================
# SUITE 2: REAL MULTI-WORKER WALL-CLOCK MAKESPAN & RAM CONSTRAINT ABLATION
# ==============================================================================

def run_suite2_makespan():
    print("[Suite 2] Running real affinity-pinned multi-worker wall-clock makespan benchmarks...")
    X, y, _ = datasets.make_nonlinear_mlp_dataset(n_total=30000, n_features=10, seed=42)
    (X_tr, y_tr), (X_val, y_val), (X_te, y_te) = datasets.split_train_val_test(X, y, seed=42)
    # 18,000 train / 6,000 val / 6,000 test
    tmp_dir = tempfile.mkdtemp(prefix="grid_s2_")
    tr_file = os.path.join(tmp_dir, "train.txt")
    val_file = os.path.join(tmp_dir, "val.txt")
    te_file = os.path.join(tmp_dir, "test.txt")
    datasets.write_csv_dataset(tr_file, X_tr, y_tr)
    datasets.write_csv_dataset(val_file, X_val, y_val)
    datasets.write_csv_dataset(te_file, X_te, y_te)

    # Launch 4 real GridApp workers on DISJOINT CPU masks:
    # W1: 8 cores [0..7], W2: 4 cores [8..11], W3: 2 cores [12..13], W4: 1 core [14] (CPU 15 left for Master)
    procs = {}
    specs = {}
    try:
        for port, cores, start_c in [(18001, 8, 0), (18002, 4, 8), (18003, 2, 12), (18004, 1, 14)]:
            procs[port] = _spawn_pinned_worker(port, cores, start_core=start_c)
            ep = f"127.0.0.1:{port}"
            specs[ep] = _probe_worker_specs(ep)

        configs = {
            "2-Node": ["127.0.0.1:18001", "127.0.0.1:18003"],
            "3-Node": ["127.0.0.1:18001", "127.0.0.1:18002", "127.0.0.1:18003"],
            "4-Node": ["127.0.0.1:18001", "127.0.0.1:18002", "127.0.0.1:18003", "127.0.0.1:18004"],
        }

        cluster_out = {}
        script_path = os.path.join(ROOT_DIR, "ai_script.py")
        strategies = ["equal", "cores", "legacy", "calibrated"]

        for cname, eps in configs.items():
            n_rep = 8 if cname == "4-Node" else 5
            strat_data = {}
            for strat in strategies:
                wall_times = []
                imbalances = []
                test_accs = []
                per_w_exec = {ep: [] for ep in eps}
                last_alloc = None
                for r in range(n_rep):
                    res = AITrainer.data_splitting(
                        eps, script_path, tr_file, GridApp.upload_file_in_chunks, GridApp.format_bytes,
                        wkr_specs=specs, l_rate=0.25, val_path=val_file, test_path=te_file,
                        epochs=180, model_type="mlp", strategy=strat, seed=42 + r,
                        save_artifacts=False, quiet=True,
                    )
                    wall_times.append(res["cluster_wall_s"])
                    last_alloc = res["alloc"]
                    w_times = [v["exec_rt_s"] for v in res["worker_results"].values() if v.get("success")]
                    for ep in eps:
                        if res["worker_results"].get(ep, {}).get("success"):
                            per_w_exec[ep].append(res["worker_results"][ep]["exec_rt_s"])
                    imbalances.append(max(w_times) / (sum(w_times) / len(w_times)))
                    test_accs.append(res["test_metrics"]["accuracy"] * 100.0)
                pred_rel = max(last_alloc[ep] / max(1e-6, specs[ep]["spec_score"]) for ep in eps)
                strat_data[strat] = {
                    "wall_s": summarize(wall_times),
                    "raw_wall_s": wall_times,
                    "imbalance_ratio": summarize(imbalances),
                    "test_acc_pct": summarize(test_accs),
                    "alloc": last_alloc,
                    "per_worker_mean_s": {ep: round(float(np.mean(per_w_exec[ep])), 4) for ep in eps},
                    "predicted_rel_makespan": round(pred_rel, 4),
                }

            # Paired t-test p-values against Equal baseline
            eq_raw = strat_data["equal"]["raw_wall_s"]
            eq_m = strat_data["equal"]["wall_s"]["mean"]
            eq_pred = strat_data["equal"]["predicted_rel_makespan"]
            for strat in ["cores", "legacy", "calibrated"]:
                p_val = paired_ttest_p(eq_raw, strat_data[strat]["raw_wall_s"])
                st_m = strat_data[strat]["wall_s"]["mean"]
                st_pred = strat_data[strat]["predicted_rel_makespan"]
                strat_data[strat]["speedup_pct_vs_equal"] = round(((eq_m - st_m) / eq_m) * 100.0, 2)
                strat_data[strat]["predicted_drop_pct_vs_equal"] = round(((eq_pred - st_pred) / eq_pred) * 100.0, 2)
                strat_data[strat]["p_vs_equal"] = round(p_val, 6)
            for strat in strategies:
                del strat_data[strat]["raw_wall_s"]

            cluster_out[cname] = strat_data

        # 2b. RAM-Constraint Admission Test on 4-Node (Worker 18004 capped at 800 rows)
        eps_4 = configs["4-Node"]
        alloc_unconstrained, _, _ = AITrainer.allocate_shards(len(y_tr), eps_4, specs, strategy="calibrated")
        res_ram = AITrainer.data_splitting(
            eps_4, script_path, tr_file, GridApp.upload_file_in_chunks, GridApp.format_bytes,
            wkr_specs=specs, l_rate=0.25, val_path=val_file, test_path=te_file,
            epochs=180, model_type="mlp", strategy="calibrated",
            ram_caps={"127.0.0.1:18004": 800}, save_artifacts=False, quiet=True,
        )
        ram_test = {
            "total_train_rows": len(y_tr),
            "unconstrained_alloc": alloc_unconstrained,
            "ram_capped_alloc": res_ram["alloc"],
            "sum_preserved": sum(res_ram["alloc"].values()) == len(y_tr),
            "wall_s": res_ram["cluster_wall_s"],
            "test_acc_pct": round(res_ram["test_metrics"]["accuracy"] * 100.0, 2),
        }
    finally:
        for p in procs.values():
            p.terminate()
            p.wait(timeout=3)
        for fn in os.listdir(tmp_dir):
            os.remove(os.path.join(tmp_dir, fn))
        os.rmdir(tmp_dir)

    return {"worker_specs": specs, "clusters": cluster_out, "ram_constraint_test": ram_test}


# ==============================================================================
# SUITE 3: ML BASELINES, IID VS NON-IID, SENSITIVITY, & SCALING (n=10 SEEDS)
# ==============================================================================

def _run_ml_method_set(X_tr, y_tr, X_val, y_val, X_te, y_te, model_type, lr, epochs,
                       shard_counts, non_iid=False, seed=42, min_weight=0.01, corrupt_last=False):
    """Evaluates Centralized, 4 One-Shot aggregations, and Iterative FedAvg on one seed."""
    # 1. Centralized baseline (single-process fast NumPy for mathematical ML comparison)
    p_cent, _, _, cent_hist, t_cent = ai_script.train_model_array(
        X_tr, y_tr, learning_rate=lr, epochs=epochs, model_type=model_type, seed=seed, cores=1, record_history=True
    )
    e_cent = ai_script.evaluate_params(X_te, y_te, p_cent, model_type=model_type)

    # Partition shards
    shards = datasets.partition_data(X_tr, y_tr, shard_counts, non_iid=non_iid, seed=seed)

    # Train local workers (One-Shot)
    local_models = []
    for idx, (sx, sy) in enumerate(shards):
        sy_use = sy.copy()
        if corrupt_last and idx == len(shards) - 1:
            if model_type == "linear":
                sy_use = -sy_use + 50.0
            else:
                sy_use = 1.0 - sy_use
        p_loc, _, div, loc_hist, _ = ai_script.train_model_array(
            sx, sy_use, learning_rate=lr, epochs=epochs, model_type=model_type, seed=seed, cores=1
        )
        v_eval = ai_script.evaluate_params(X_val, y_val, p_loc, model_type=model_type)
        m_dict = {
            "worker_ip": f"W{idx+1}",
            "train_samples": len(sy_use),
            "val_loss": v_eval["loss"],
            "val_r2": v_eval["r2_score"],
            "val_acc": v_eval["accuracy"],
            "diverged": div,
        }
        m_dict.update(ai_script.serialize_params(p_loc, model_type=model_type))
        if not div:
            local_models.append(m_dict)

    out = {"centralized": {"eval": e_cent, "time_s": t_cent, "hist": cent_hist}, "local_models": local_models}
    for agg_mode in ["equal", "sample", "val_sample", "softmax_val"]:
        members = AITrainer.compute_council_weights(
            local_models, len(y_tr), model_type=model_type, agg_mode=agg_mode, min_weight=min_weight
        )
        agg_dict = AITrainer.aggregate_member_models(members, model_type=model_type)
        agg_p = AITrainer._model_dict_to_params(agg_dict, model_type=model_type)
        out[agg_mode] = ai_script.evaluate_params(X_te, y_te, agg_p, model_type=model_type)

    # 6. Iterative FedAvg (R=30 rounds for MLP, R=20 for linear/logistic; fixed total steps = epochs)
    rounds = 30 if model_type == "mlp" else 20
    loc_ep = max(1, epochs // rounds)
    n_features = X_tr.shape[1]
    g_params = ai_script.init_model_params(n_features, model_type=model_type, hidden_dim=32, seed=seed)
    g_dict = ai_script.serialize_params(g_params, model_type=model_type)
    fed_hist = []
    for r in range(1, rounds + 1):
        round_ms = []
        for idx, (sx, sy) in enumerate(shards):
            sy_use = sy.copy()
            if corrupt_last and idx == len(shards) - 1:
                sy_use = (-sy_use + 50.0) if model_type == "linear" else (1.0 - sy_use)
            p_r, _, div_r, _, _ = ai_script.train_model_array(
                sx, sy_use, learning_rate=lr, epochs=loc_ep, model_type=model_type,
                seed=seed + r, init_weights=g_dict, cores=1
            )
            if not div_r:
                md = {"worker_ip": f"W{idx+1}", "weight": float(len(sy_use))}
                md.update(ai_script.serialize_params(p_r, model_type=model_type))
                round_ms.append(md)
        g_dict = AITrainer.aggregate_member_models(round_ms, model_type=model_type)
        g_params = AITrainer._model_dict_to_params(g_dict, model_type=model_type)
        v_r = ai_script.evaluate_params(X_val, y_val, g_params, model_type=model_type)
        fed_hist.append({"round": r, "val_loss": round(v_r["loss"], 5), "val_score": round(v_r["r2_score"], 5)})
    out["fedavg"] = {
        "eval": ai_script.evaluate_params(X_te, y_te, g_params, model_type=model_type),
        "hist": fed_hist,
    }
    return out


def run_suite3_ml_baselines():
    print("[Suite 3] Running 6-baseline ML evaluation (Linear, Logistic, MLP; IID & Non-IID; 10 seeds)...")
    shard_counts = [2800, 1600, 1000, 600]  # 6000 training rows proportional to [8,4,2,1] cores
    seeds = list(range(42, 52))

    # 3a. Linear Regression across 3 noise levels (sigma = 0.1, 0.5, 1.5) + Logistic + MLP (IID & Non-IID)
    benchmarks_spec = [
        ("linear_sigma_0.1", "linear", 0.05, 200, lambda s: datasets.make_linear_dataset(10000, 10, 0.1, s)),
        ("linear_sigma_0.5", "linear", 0.05, 200, lambda s: datasets.make_linear_dataset(10000, 10, 0.5, s)),
        ("linear_sigma_1.5", "linear", 0.05, 200, lambda s: datasets.make_linear_dataset(10000, 10, 1.5, s)),
        ("logistic_cls", "logistic", 0.15, 200, lambda s: datasets.make_logistic_dataset(10000, 10, 0.6, s)),
        ("nonlinear_mlp", "mlp", 0.25, 300, lambda s: datasets.make_nonlinear_mlp_dataset(10000, 10, 0.25, s)),
    ]

    methods = ["centralized", "equal", "sample", "val_sample", "softmax_val", "fedavg"]
    results_table = {}
    conv_curves = {}

    for bname, mtype, lr, epochs, gen_fn in benchmarks_spec:
        results_table[bname] = {}
        for dist_mode, non_iid in [("iid", False), ("non_iid", True)]:
            agg_metrics = {m: {"loss": [], "score": [], "f1": []} for m in methods}
            for s in seeds:
                X, y, _ = gen_fn(s)
                (X_tr, y_tr), (X_val, y_val), (X_te, y_te) = datasets.split_train_val_test(X, y, seed=s)
                run_res = _run_ml_method_set(
                    X_tr, y_tr, X_val, y_val, X_te, y_te, mtype, lr, epochs, shard_counts, non_iid=non_iid, seed=s
                )
                for m in methods:
                    ev = run_res[m]["eval"] if m in ("centralized", "fedavg") else run_res[m]
                    agg_metrics[m]["loss"].append(ev["loss"])
                    agg_metrics[m]["score"].append(ev["r2_score"] * 100.0 if mtype == "linear" else ev["accuracy"] * 100.0)
                    agg_metrics[m]["f1"].append(ev["f1"] * 100.0)

                # Capture representative convergence curves on seed 42 for MLP & Linear
                if s == 42 and bname in ("linear_sigma_0.5", "nonlinear_mlp"):
                    conv_curves[f"{bname}_{dist_mode}"] = {
                        "centralized_epochs": run_res["centralized"]["hist"],
                        "fedavg_rounds": run_res["fedavg"]["hist"],
                    }

            results_table[bname][dist_mode] = {
                m: {
                    "test_loss": summarize(agg_metrics[m]["loss"]),
                    "primary_pct": summarize(agg_metrics[m]["score"]),
                    "f1_pct": summarize(agg_metrics[m]["f1"]),
                }
                for m in methods
            }

    # 3b. Per-worker local convergence curves across unequal shard sizes (MLP IID, seed 42)
    X_m, y_m, _ = datasets.make_nonlinear_mlp_dataset(10000, 10, 0.25, 42)
    (X_tr, y_tr), (X_val, y_val), _ = datasets.split_train_val_test(X_m, y_m, seed=42)
    shards_m = datasets.partition_data(X_tr, y_tr, shard_counts, non_iid=False, seed=42)
    worker_curves = {}
    for idx, (sx, sy) in enumerate(shards_m):
        _, _, _, w_hist, _ = ai_script.train_model_array(
            sx, sy, learning_rate=0.25, epochs=300, model_type="mlp", seed=42, cores=1, record_history=True
        )
        worker_curves[f"W{idx+1}_{len(sy)}rows"] = w_hist

    # 3c. Weight-floor sensitivity (min_weight) + Corrupted-worker robustness (MLP IID, 46.7% W1 poisoned, n=10 seeds)
    # Train clean & corrupted local models ONCE per seed, then sweep min_weight analytically
    clean_seed_cache = []
    corrupt_seed_cache = []
    for s in seeds:
        X, y, _ = datasets.make_nonlinear_mlp_dataset(10000, 10, 0.25, s)
        (X_tr, y_tr), (X_val, y_val), (X_te, y_te) = datasets.split_train_val_test(X, y, seed=s)
        shards_s = datasets.partition_data(X_tr, y_tr, shard_counts, non_iid=False, seed=s)
        clean_ms, corrupt_ms = [], []
        for idx, (sx, sy) in enumerate(shards_s):
            p_c, _, div_c, _, _ = ai_script.train_model_array(sx, sy, 0.25, 300, "mlp", seed=s, cores=1)
            vc = ai_script.evaluate_params(X_val, y_val, p_c, "mlp")
            mc = {"worker_ip": f"W{idx+1}", "train_samples": len(sy), "val_loss": vc["loss"], "val_r2": vc["r2_score"], "val_acc": vc["accuracy"], "diverged": div_c}
            mc.update(ai_script.serialize_params(p_c, "mlp"))
            if not div_c:
                clean_ms.append(mc)
            if idx == 0:
                sy_bad = 1.0 - sy
                p_b, _, div_b, _, _ = ai_script.train_model_array(sx, sy_bad, 0.25, 300, "mlp", seed=s, cores=1)
                vb = ai_script.evaluate_params(X_val, y_val, p_b, "mlp")
                mb = {"worker_ip": f"W{idx+1}", "train_samples": len(sy), "val_loss": vb["loss"], "val_r2": vb["r2_score"], "val_acc": vb["accuracy"], "diverged": div_b}
                mb.update(ai_script.serialize_params(p_b, "mlp"))
                if not div_b:
                    corrupt_ms.append(mb)
            else:
                if not div_c:
                    corrupt_ms.append(mc)
        clean_seed_cache.append((clean_ms, len(y_tr), X_te, y_te))
        corrupt_seed_cache.append((corrupt_ms, len(y_tr), X_te, y_te))

    sensitivity = {}
    for eps_min in [0.0, 0.01, 0.05, 0.10]:
        accs_clean = []
        accs_corrupt = {"sample": [], "val_sample": [], "softmax_val": []}
        for clean_ms, n_tr, X_te, y_te in clean_seed_cache:
            mem = AITrainer.compute_council_weights(clean_ms, n_tr, "mlp", "val_sample", min_weight=eps_min)
            ev = ai_script.evaluate_params(X_te, y_te, AITrainer._model_dict_to_params(AITrainer.aggregate_member_models(mem, "mlp"), "mlp"), "mlp")
            accs_clean.append(ev["accuracy"] * 100.0)
        for corrupt_ms, n_tr, X_te, y_te in corrupt_seed_cache:
            for am in ["sample", "val_sample", "softmax_val"]:
                mem = AITrainer.compute_council_weights(corrupt_ms, n_tr, "mlp", am, min_weight=eps_min)
                ev = ai_script.evaluate_params(X_te, y_te, AITrainer._model_dict_to_params(AITrainer.aggregate_member_models(mem, "mlp"), "mlp"), "mlp")
                accs_corrupt[am].append(ev["accuracy"] * 100.0)
        sensitivity[str(eps_min)] = {
            "clean_val_sample_acc": summarize(accs_clean),
            "corrupted_sample_acc": summarize(accs_corrupt["sample"]),
            "corrupted_val_sample_acc": summarize(accs_corrupt["val_sample"]),
            "corrupted_softmax_acc": summarize(accs_corrupt["softmax_val"]),
        }

    # 3d. FedAvg synchronization frequency sweep on Non-IID MLP (fixed 300 total gradient steps, n=10 seeds)
    fedavg_rounds_sweep = {}
    for R_rounds in [1, 5, 10, 30]:
        loc_ep_s = 300 // R_rounds
        r_accs, r_losses = [], []
        for s in seeds:
            X, y, _ = datasets.make_nonlinear_mlp_dataset(10000, 10, 0.25, s)
            (X_tr, y_tr), _, (X_te, y_te) = datasets.split_train_val_test(X, y, seed=s)
            shards_s = datasets.partition_data(X_tr, y_tr, shard_counts, non_iid=True, seed=s)
            g_params = ai_script.init_model_params(10, "mlp", hidden_dim=32, seed=s)
            g_dict = ai_script.serialize_params(g_params, "mlp")
            for rr in range(1, R_rounds + 1):
                rms = []
                for idx_w, (sx, sy) in enumerate(shards_s):
                    pw, _, div_w, _, _ = ai_script.train_model_array(
                        sx, sy, learning_rate=0.25, epochs=loc_ep_s, model_type="mlp",
                        seed=s + rr, init_weights=g_dict, cores=1
                    )
                    if not div_w:
                        md = {"worker_ip": f"W{idx_w+1}", "weight": float(len(sy))}
                        md.update(ai_script.serialize_params(pw, "mlp"))
                        rms.append(md)
                g_dict = AITrainer.aggregate_member_models(rms, "mlp")
            ev_f = ai_script.evaluate_params(X_te, y_te, AITrainer._model_dict_to_params(g_dict, "mlp"), "mlp")
            r_accs.append(ev_f["accuracy"] * 100.0)
            r_losses.append(ev_f["loss"])
        fedavg_rounds_sweep[str(R_rounds)] = {
            "rounds": R_rounds,
            "local_epochs": loc_ep_s,
            "test_acc_pct": summarize(r_accs),
            "test_loss": summarize(r_losses),
        }

    # 3e. Test-Set Leakage Audit on small noisy dataset (240 rows, non-IID 4-node)
    # Demonstrates optimism bias when selection/weighting touches test set vs held-out val split
    leak_selected_mse, leak_true_test_mse, clean_val_test_mse = [], [], []
    for s in seeds:
        X_l, y_l, _ = datasets.make_linear_dataset(240, 10, 1.5, s)
        (X_tr_l, y_tr_l), (X_val_l, y_val_l), (X_te_l, y_te_l) = datasets.split_train_val_test(X_l, y_l, train_frac=150/240, val_frac=50/240, seed=s)
        X_fresh_te, y_fresh_te, _ = datasets.make_linear_dataset(500, 10, 1.5, s + 1000)
        sh_l = datasets.partition_data(X_tr_l, y_tr_l, [70, 40, 25, 15], non_iid=True, seed=s)
        l_mods, c_mods = [], []
        for idx_w, (sx, sy) in enumerate(sh_l):
            best_p_leak, best_mse_leak = None, 1e9
            best_p_clean, best_mse_clean = None, 1e9
            for lr_c in [0.005, 0.01, 0.03, 0.05, 0.08]:
                p_t, _, div_t, _, _ = ai_script.train_model_array(sx, sy, lr_c, 200, "linear", seed=s, cores=1)
                if div_t:
                    continue
                ev_t = ai_script.evaluate_params(X_te_l, y_te_l, p_t, "linear")
                ev_v = ai_script.evaluate_params(X_val_l, y_val_l, p_t, "linear")
                if ev_t["mse"] < best_mse_leak:
                    best_mse_leak = ev_t["mse"]
                    best_p_leak = (p_t, ev_t)
                if ev_v["mse"] < best_mse_clean:
                    best_mse_clean = ev_v["mse"]
                    best_p_clean = (p_t, ev_v)
            ml = {"worker_ip": f"W{idx_w+1}", "train_samples": len(sy), "val_r2": best_p_leak[1]["r2_score"]}
            ml.update(ai_script.serialize_params(best_p_leak[0], "linear"))
            l_mods.append(ml)
            mc = {"worker_ip": f"W{idx_w+1}", "train_samples": len(sy), "val_r2": best_p_clean[1]["r2_score"]}
            mc.update(ai_script.serialize_params(best_p_clean[0], "linear"))
            c_mods.append(mc)
        agg_leak = AITrainer._model_dict_to_params(AITrainer.aggregate_member_models(
            AITrainer.compute_council_weights(l_mods, len(y_tr_l), "linear", "softmax_val"), "linear"), "linear")
        agg_clean = AITrainer._model_dict_to_params(AITrainer.aggregate_member_models(
            AITrainer.compute_council_weights(c_mods, len(y_tr_l), "linear", "softmax_val"), "linear"), "linear")
        leak_selected_mse.append(ai_script.evaluate_params(X_te_l, y_te_l, agg_leak, "linear")["mse"])
        leak_true_test_mse.append(ai_script.evaluate_params(X_fresh_te, y_fresh_te, agg_leak, "linear")["mse"])
        clean_val_test_mse.append(ai_script.evaluate_params(X_fresh_te, y_fresh_te, agg_clean, "linear")["mse"])
    leakage_audit = {
        "leaked_reported_mse": summarize(leak_selected_mse),
        "leaked_unseen_pop_mse": summarize(leak_true_test_mse),
        "clean_val_unseen_pop_mse": summarize(clean_val_test_mse),
    }

    # 3f. Dataset size scaling (1k -> 50k on MLP Centralized)
    scaling_rows = []
    for n_tot in [1000, 5000, 10000, 25000, 50000]:
        X, y, _ = datasets.make_nonlinear_mlp_dataset(n_tot, 10, 0.25, 42)
        (X_tr, y_tr), (_, _), (X_te, y_te) = datasets.split_train_val_test(X, y, seed=42)
        p_c, _, _, _, t_c = ai_script.train_model_array(X_tr, y_tr, 0.25, 200, "mlp", seed=42)
        ev_c = ai_script.evaluate_params(X_te, y_te, p_c, "mlp")
        scaling_rows.append({
            "n_total": n_tot,
            "n_train": len(y_tr),
            "central_train_s": round(t_c, 4),
            "central_test_acc_pct": round(ev_c["accuracy"] * 100.0, 2),
        })

    return {
        "baselines": results_table,
        "convergence_curves": conv_curves,
        "worker_shard_curves": worker_curves,
        "weight_sensitivity": sensitivity,
        "fedavg_rounds_sweep": fedavg_rounds_sweep,
        "leakage_audit": leakage_audit,
        "dataset_scaling": scaling_rows,
    }


# ==============================================================================
# SUITE 4: NETWORK LOOPBACK, CHUNK SWEEP, SCALABILITY, FIFO QUEUE, FAULT, HMAC
# ==============================================================================

def _raw_tcp_send_recv(payload_bytes, chunk_size=1024 * 1024):
    """Measures raw TCP loopback streaming baseline (no HTTP/XML/Base64)."""
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    port = srv.getsockname()[1]

    received = [0]
    def _srv_loop():
        conn, _ = srv.accept()
        with conn:
            while True:
                buf = conn.recv(65536)
                if not buf:
                    break
                received[0] += len(buf)
        srv.close()

    t_srv = threading.Thread(target=_srv_loop, daemon=True)
    t_srv.start()

    t0 = time.perf_counter()
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as cli:
        cli.connect(("127.0.0.1", port))
        for off in range(0, len(payload_bytes), chunk_size):
            cli.sendall(payload_bytes[off:off + chunk_size])
    t_srv.join(timeout=10)
    dt = time.perf_counter() - t0
    return dt


def run_suite4_system_and_network():
    print("[Suite 4] Running network transport, chunk-size, scalability, FIFO, fault, & HMAC benchmarks...")
    tmp_dir = tempfile.mkdtemp(prefix="grid_s4_")

    # 4a & 4b. Loopback XML-RPC vs Raw TCP (1, 5, 10 MB) + Chunk Size Sweep (5 MB)
    xml_vs_tcp = {}
    chunk_sweep = {}
    _, stop_srv = GridApp.start_worker_server(host="127.0.0.1", port=18010, max_concurrent_jobs=1, quiet=True)
    try:
        proxy = GridApp.make_worker_proxy("127.0.0.1:18010", timeout=60.0)
        for mb in [1, 5, 10]:
            pfile = os.path.join(tmp_dir, f"pay_{mb}.bin")
            raw_bytes = b"A" * (mb * 1024 * 1024)
            with open(pfile, "wb") as f:
                f.write(raw_bytes)
            xml_mbps, tcp_mbps = [], []
            for _ in range(10):
                t0 = time.perf_counter()
                GridApp.upload_file_in_chunks(proxy, pfile, f"tmp_net_{mb}.bin", job_id=f"net_{uuid.uuid4().hex[:6]}", quiet=True)
                dt_xml = time.perf_counter() - t0
                xml_mbps.append((mb * 8.0) / dt_xml)
                rem_f = os.path.join(GridApp.TEMP_DIR, f"tmp_net_{mb}.bin")
                if os.path.exists(rem_f):
                    os.remove(rem_f)

                dt_tcp = _raw_tcp_send_recv(raw_bytes)
                tcp_mbps.append((mb * 8.0) / dt_tcp)
            xml_vs_tcp[f"{mb}MB"] = {
                "xmlrpc_mbps": summarize(xml_mbps),
                "raw_tcp_mbps": summarize(tcp_mbps),
            }

        # 4b. Chunk size sweep on 5 MB payload
        p5 = os.path.join(tmp_dir, "pay_5.bin")
        for ckb in [64, 256, 1024, 4096]:
            c_bytes = ckb * 1024
            mbps_list, ms_list = [], []
            for _ in range(10):
                t0 = time.perf_counter()
                GridApp.upload_file_in_chunks(
                    proxy, p5, "tmp_cs.bin", job_id=f"cs_{uuid.uuid4().hex[:6]}",
                    chunk_size=c_bytes, quiet=True,
                )
                dt = time.perf_counter() - t0
                ms_list.append(dt * 1000.0)
                mbps_list.append((5.0 * 8.0) / dt)
                rem_f = os.path.join(GridApp.TEMP_DIR, "tmp_cs.bin")
                if os.path.exists(rem_f):
                    os.remove(rem_f)
            chunk_sweep[f"{ckb}KB"] = {"upload_ms": summarize(ms_list), "mbps": summarize(mbps_list)}
    finally:
        stop_srv()

    # 4c. Scalability across K = 1, 2, 4, 6, 8 real worker processes (2 cores each where possible, or 16//K)
    X_sc, y_sc, _ = datasets.make_nonlinear_mlp_dataset(40000, 10, 0.25, 42)
    (X_tr, y_tr), (X_val, y_val), (X_te, y_te) = datasets.split_train_val_test(X_sc, y_sc, seed=42)
    tr_sc = os.path.join(tmp_dir, "sc_tr.txt")
    val_sc = os.path.join(tmp_dir, "sc_val.txt")
    te_sc = os.path.join(tmp_dir, "sc_te.txt")
    datasets.write_csv_dataset(tr_sc, X_tr, y_tr)
    datasets.write_csv_dataset(val_sc, X_val, y_val)
    datasets.write_csv_dataset(te_sc, X_te, y_te)

    scalability = []
    for K in [1, 2, 4, 6, 8]:
        cores_per_w = max(1, 16 // K)
        w_procs = {}
        w_specs = {}
        eps = []
        try:
            for idx in range(K):
                port = 18100 + idx
                ep = f"127.0.0.1:{port}"
                eps.append(ep)
                w_procs[port] = _spawn_pinned_worker(port, cores_per_w, start_core=idx * cores_per_w)
                w_specs[ep] = _probe_worker_specs(ep)
            wall_l, up_l, exec_l = [], [], []
            for r in range(5):
                res = AITrainer.data_splitting(
                    eps, os.path.join(ROOT_DIR, "ai_script.py"), tr_sc,
                    GridApp.upload_file_in_chunks, GridApp.format_bytes, wkr_specs=w_specs,
                    l_rate=0.25, val_path=val_sc, test_path=te_sc, epochs=120,
                    model_type="mlp", strategy="calibrated", seed=42 + r,
                    save_artifacts=False, quiet=True,
                )
                wall_l.append(res["cluster_wall_s"])
                up_l.append(max(v["upload_s"] for v in res["worker_results"].values() if v.get("success")))
                exec_l.append(max(v["exec_rt_s"] for v in res["worker_results"].values() if v.get("success")))
            scalability.append({
                "K": K,
                "cores_per_worker": cores_per_w,
                "total_wall_s": summarize(wall_l),
                "max_upload_s": summarize(up_l),
                "max_exec_s": summarize(exec_l),
            })
        finally:
            for p in w_procs.values():
                p.terminate()
                p.wait(timeout=3)

    # 4d. FIFO Queue (max_concurrent=1) vs Concurrent (2, 4) under 4 simultaneous submissions
    cpu_job = os.path.join(tmp_dir, "cpu_burn.py")
    with open(cpu_job, "w", encoding="utf-8") as cf:
        cf.write("import time\nt0=time.perf_counter()\ns=0.0\nfor i in range(1, 2000000): s += (i*0.0001)\nprint(round(time.perf_counter()-t0, 4))\n")

    queue_bench = {}
    for mc in [1, 2, 4]:
        _, stop_q = GridApp.start_worker_server(host="127.0.0.1", port=18020, max_concurrent_jobs=mc, quiet=True)
        try:
            tot_times, per_job_rt = [], []
            for _ in range(5):
                job_rts = []
                lock_q = threading.Lock()
                def _sub(idx_j):
                    pr = GridApp.make_worker_proxy("127.0.0.1:18020", timeout=30.0)
                    jid = f"q_{mc}_{idx_j}_{uuid.uuid4().hex[:4]}"
                    rname = f"temp_q_{jid}.py"
                    GridApp.upload_file_in_chunks(pr, cpu_job, rname, job_id=jid, quiet=True)
                    t_c = time.perf_counter()
                    pr.execute_job(rname, jid)
                    with lock_q:
                        job_rts.append(time.perf_counter() - t_c)

                t0 = time.perf_counter()
                ths = [threading.Thread(target=_sub, args=(j,)) for j in range(4)]
                for t in ths:
                    t.start()
                for t in ths:
                    t.join()
                tot_times.append(time.perf_counter() - t0)
                per_job_rt.append(max(job_rts))
            queue_bench[f"concurrency_{mc}"] = {
                "batch_wall_s": summarize(tot_times),
                "max_job_wait_plus_exec_s": summarize(per_job_rt),
            }
        finally:
            stop_q()

    # 4e. Live Fault Injection & Recovery (n=5 runs)
    X_fi, y_fi, _ = datasets.make_nonlinear_mlp_dataset(10000, 10, 0.25, 42)
    (X_tr_f, y_tr_f), (X_va_f, y_va_f), (X_te_f, y_te_f) = datasets.split_train_val_test(X_fi, y_fi, seed=42)
    tr_fi = os.path.join(tmp_dir, "fi_tr.txt")
    val_fi = os.path.join(tmp_dir, "fi_val.txt")
    te_fi = os.path.join(tmp_dir, "fi_te.txt")
    datasets.write_csv_dataset(tr_fi, X_tr_f, y_tr_f)
    datasets.write_csv_dataset(val_fi, X_va_f, y_va_f)
    datasets.write_csv_dataset(te_fi, X_te_f, y_te_f)

    fi_runs = []
    for r in range(5):
        fi_procs = {}
        fi_specs = {}
        fi_eps = []
        try:
            for idx, (cores, start_c) in enumerate([(8, 0), (4, 8), (2, 12), (1, 14)]):
                port = 18200 + idx
                ep = f"127.0.0.1:{port}"
                fi_eps.append(ep)
                fi_procs[port] = _spawn_pinned_worker(port, cores, start_core=start_c)
                fi_specs[ep] = _probe_worker_specs(ep)

            # Kill Worker 4 immediately after 80ms in a background thread to simulate mid-job crash
            def _killer():
                time.sleep(0.08)
                fi_procs[18203].terminate()
                fi_procs[18203].wait(timeout=3)

            kt = threading.Thread(target=_killer, daemon=True)
            kt.start()
            res_fi = AITrainer.data_splitting(
                fi_eps, os.path.join(ROOT_DIR, "ai_script.py"), tr_fi,
                GridApp.upload_file_in_chunks, GridApp.format_bytes, wkr_specs=fi_specs,
                l_rate=0.25, val_path=val_fi, test_path=te_fi, epochs=200,
                model_type="mlp", strategy="calibrated", seed=42 + r,
                enable_recovery=True, timeout=5.0, save_artifacts=False, quiet=True,
            )
            kt.join(timeout=3)
            rec_ev = res_fi["recovery_events"]
            fi_runs.append({
                "recovered": len(rec_ev) > 0 and rec_ev[0]["recovered"],
                "recovery_s": rec_ev[0]["recovery_s"] if rec_ev else 0.0,
                "total_wall_s": res_fi["cluster_wall_s"],
                "test_acc_pct": round(res_fi["test_metrics"]["accuracy"] * 100.0, 2),
            })
        finally:
            for p in fi_procs.values():
                if p.poll() is None:
                    p.terminate()
                    p.wait(timeout=3)

    fault_summary = {
        "success_rate_pct": round(sum(1 for r in fi_runs if r["recovered"]) / len(fi_runs) * 100.0, 1),
        "recovery_s": summarize([r["recovery_s"] for r in fi_runs]),
        "total_wall_s": summarize([r["total_wall_s"] for r in fi_runs]),
        "recovered_test_acc_pct": summarize([r["test_acc_pct"] for r in fi_runs]),
    }

    # 4f. HMAC-SHA256 Auth Overhead & Rejection Verification (n=20 calls)
    tiny_job = os.path.join(tmp_dir, "tiny_ok.py")
    with open(tiny_job, "w", encoding="utf-8") as tf:
        tf.write("print('OK')\n")

    secret = "gridapp-benchmark-secret-2026"
    open_ms, hmac_ms = [], []
    rejected_missing = False
    rejected_tampered = False

    _, stop_open = GridApp.start_worker_server(host="127.0.0.1", port=18030, max_concurrent_jobs=1, quiet=True, auth_secret="")
    _, stop_auth = GridApp.start_worker_server(host="127.0.0.1", port=18031, max_concurrent_jobs=1, quiet=True, auth_secret=secret)
    try:
        p_open = GridApp.make_worker_proxy("127.0.0.1:18030", timeout=10.0)
        p_auth = GridApp.make_worker_proxy("127.0.0.1:18031", timeout=10.0)
        for _ in range(20):
            jid1 = f"o_{uuid.uuid4().hex[:6]}"
            t0 = time.perf_counter()
            GridApp.upload_file_in_chunks(p_open, tiny_job, f"temp_{jid1}.py", job_id=jid1, auth_secret="", quiet=True)
            p_open.execute_job(f"temp_{jid1}.py", jid1)
            open_ms.append((time.perf_counter() - t0) * 1000.0)

            jid2 = f"a_{uuid.uuid4().hex[:6]}"
            t1 = time.perf_counter()
            GridApp.upload_file_in_chunks(p_auth, tiny_job, f"temp_{jid2}.py", job_id=jid2, auth_secret=secret, quiet=True)
            tok = GridApp.compute_hmac_token(secret, "execute_job", f"temp_{jid2}.py", jid2)
            p_auth.execute_job(f"temp_{jid2}.py", jid2, tok)
            hmac_ms.append((time.perf_counter() - t1) * 1000.0)

        # Verify unsigned & tampered rejection
        try:
            p_auth.execute_job("temp_bad.py", "bad1")
        except Exception as e:
            rejected_missing = "PermissionError" in str(e) or "Unauthorized" in str(e)
        try:
            bad_tok = GridApp.compute_hmac_token("wrong-secret", "execute_job", "temp_bad.py", "bad2")
            p_auth.execute_job("temp_bad.py", "bad2", bad_tok)
        except Exception as e:
            rejected_tampered = "PermissionError" in str(e) or "Unauthorized" in str(e)
    finally:
        stop_open()
        stop_auth()

    hmac_summary = {
        "unsigned_ms": summarize(open_ms),
        "hmac_signed_ms": summarize(hmac_ms),
        "overhead_ms": round(summarize(hmac_ms)["mean"] - summarize(open_ms)["mean"], 2),
        "rejected_missing_token": rejected_missing,
        "rejected_tampered_token": rejected_tampered,
    }

    for fn in os.listdir(tmp_dir):
        os.remove(os.path.join(tmp_dir, fn))
    os.rmdir(tmp_dir)

    return {
        "xml_vs_tcp": xml_vs_tcp,
        "chunk_sweep": chunk_sweep,
        "scalability": scalability,
        "queue_vs_concurrency": queue_bench,
        "fault_injection": fault_summary,
        "hmac_security": hmac_summary,
    }


def main():
    t_all = time.perf_counter()
    results = {
        "metadata": get_machine_metadata(),
        "suite1_handshake": run_suite1_handshake(),
        "suite2_makespan": run_suite2_makespan(),
        "suite3_ml_baselines": run_suite3_ml_baselines(),
        "suite4_system_and_network": run_suite4_system_and_network(),
    }
    results["total_benchmark_s"] = round(time.perf_counter() - t_all, 2)

    out_path = os.path.join(BENCH_DIR, "results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\n[DONE] Saved all benchmark results to {out_path} in {results['total_benchmark_s']}s")


if __name__ == "__main__":
    main()
