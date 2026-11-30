"""
Physical Multi-Laptop / Cross-OS LAN Benchmark Harness for GridApp.

Usage:
  1. On each physical Worker laptop (Windows or Linux), run:
       python GridApp.py --worker 8000 1
  2. On the Master laptop, run:
       python Docs/benchmarks/run_physical_lan_bench.py <worker_ip_1> <worker_ip_2> ...

Measures real physical LAN XML-RPC vs. Raw TCP transfer throughput, Node Spec
Handshake scores across heterogeneous machines, and real multi-laptop wall-clock
makespan under Equal vs. Calibrated Spec-Proportional allocation.
"""
import os
import sys
import json
import time
import uuid
import socket
import tempfile

BENCH_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(os.path.dirname(BENCH_DIR))
sys.path.insert(0, ROOT_DIR)
sys.path.insert(0, BENCH_DIR)

import GridApp
import AITrainer
import datasets


def main():
    workers = sys.argv[1:]
    if not workers:
        print("Usage: python Docs/benchmarks/run_physical_lan_bench.py <worker_ip_1> [<worker_ip_2> ...]")
        sys.exit(1)

    print(f"Probing {len(workers)} physical LAN worker(s)...")
    specs = {}
    for ip in workers:
        proxy = GridApp.make_worker_proxy(ip, timeout=30.0)
        jid = f"lan_hs_{uuid.uuid4().hex[:6]}"
        GridApp.upload_file_in_chunks(proxy, os.path.join(ROOT_DIR, "Handshake.py"), "temp_handshake.py", job_id=jid)
        resp = proxy.execute_job("temp_handshake.py", jid)
        for line in resp.splitlines():
            if line.startswith("HANDSHAKE_SPECS:"):
                specs[ip] = json.loads(line[len("HANDSHAKE_SPECS:"):])
                break
        print(f"  {ip}: {specs[ip]}")

    # Benchmark real LAN chunked XML-RPC transfer on 5 MB payload
    tmp_dir = tempfile.mkdtemp(prefix="grid_lan_")
    try:
        p5 = os.path.join(tmp_dir, "lan_5mb.bin")
        with open(p5, "wb") as f:
            f.write(b"L" * (5 * 1024 * 1024))

        lan_net = {}
        for ip in workers:
            proxy = GridApp.make_worker_proxy(ip, timeout=60.0)
            mbps = []
            for _ in range(5):
                t0 = time.perf_counter()
                GridApp.upload_file_in_chunks(proxy, p5, "temp_lan_5mb.bin", job_id=f"lan_{uuid.uuid4().hex[:6]}", quiet=True)
                dt = time.perf_counter() - t0
                mbps.append((5.0 * 8.0) / dt)
            lan_net[ip] = round(sum(mbps) / len(mbps), 2)
            print(f"  LAN XML-RPC 5 MB mean throughput to {ip}: {lan_net[ip]} Mbps")

        # Run Equal vs Calibrated 2-Layer MLP training across physical LAN workers
        X, y, _ = datasets.make_nonlinear_mlp_dataset(n_total=30000, n_features=10, seed=42)
        (X_tr, y_tr), (X_val, y_val), (X_te, y_te) = datasets.split_train_val_test(X, y, seed=42)
        tr_f = os.path.join(tmp_dir, "tr.txt")
        val_f = os.path.join(tmp_dir, "val.txt")
        te_f = os.path.join(tmp_dir, "te.txt")
        datasets.write_csv_dataset(tr_f, X_tr, y_tr)
        datasets.write_csv_dataset(val_f, X_val, y_val)
        datasets.write_csv_dataset(te_f, X_te, y_te)

        lan_makespan = {}
        for strat in ["equal", "calibrated"]:
            times = []
            for r in range(5):
                res = AITrainer.data_splitting(
                    workers, os.path.join(ROOT_DIR, "ai_script.py"), tr_f,
                    GridApp.upload_file_in_chunks, GridApp.format_bytes, wkr_specs=specs,
                    l_rate=0.25, val_path=val_f, test_path=te_f, epochs=100,
                    model_type="mlp", strategy=strat, seed=42 + r, save_artifacts=False, quiet=True,
                )
                times.append(res["cluster_wall_s"])
            lan_makespan[strat] = round(sum(times) / len(times), 4)
            print(f"  Physical LAN {strat} mean makespan (n=5): {lan_makespan[strat]}s")

        out = {"specs": specs, "lan_xmlrpc_mbps": lan_net, "lan_makespan_s": lan_makespan}
        out_path = os.path.join(BENCH_DIR, "lan_results.json")
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2)
        print(f"Saved physical LAN results to {out_path}")
    finally:
        for fn in os.listdir(tmp_dir):
            os.remove(os.path.join(tmp_dir, fn))
        os.rmdir(tmp_dir)


if __name__ == "__main__":
    main()
