"""
Generates 5 publication-grade 300-DPI PNG figures inside Docs/figures/
directly from verified measurements in Docs/benchmarks/results.json.
"""
import os
import json
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

BENCH_DIR = os.path.dirname(os.path.abspath(__file__))
DOCS_DIR = os.path.dirname(BENCH_DIR)
FIG_DIR = os.path.join(DOCS_DIR, "figures")
os.makedirs(FIG_DIR, exist_ok=True)


def plot_architecture():
    fig, ax = plt.subplots(figsize=(8.6, 4.9), dpi=300)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6.2)
    ax.axis("off")

    def box(x, y, w, h, title, sub="", fc="#EEF4FB", ec="#1D4E89", lw=1.4, title_sz=8.6):
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.07,rounding_size=0.11",
                           facecolor=fc, edgecolor=ec, linewidth=lw)
        ax.add_patch(p)
        if sub:
            ax.text(x + w / 2, y + h * 0.67, title, ha="center", va="center",
                    fontsize=title_sz, fontweight="bold", color="#0F2942")
            ax.text(x + w / 2, y + h * 0.28, sub, ha="center", va="center",
                    fontsize=7.0, color="#2C3E50")
        else:
            ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                    fontsize=title_sz, fontweight="bold", color="#0F2942")

    master_bg = FancyBboxPatch((0.2, 0.35), 4.2, 5.45, boxstyle="round,pad=0.1,rounding_size=0.16",
                               facecolor="#F8FAFC", edgecolor="#1D4E89", linewidth=1.6)
    worker_bg = FancyBboxPatch((5.6, 0.35), 4.2, 5.45, boxstyle="round,pad=0.1,rounding_size=0.16",
                               facecolor="#F9FBF7", edgecolor="#2E7D32", linewidth=1.6)
    ax.add_patch(master_bg)
    ax.add_patch(worker_bg)

    ax.text(2.3, 5.58, "MASTER COORDINATOR NODE", ha="center", va="center",
            fontsize=9.6, fontweight="bold", color="#1D4E89")
    ax.text(7.7, 5.58, "WORKER NODE(S)  (LAN Port 8000)", ha="center", va="center",
            fontsize=9.6, fontweight="bold", color="#1B5E20")

    box(0.42, 4.48, 3.76, 0.78, "GridApp.py (Master & Security)",
        "Dynamic Subnet | HMAC-SHA256 + Timeout | ping()", fc="#E3EFFD", ec="#1D4E89")
    box(0.42, 3.40, 1.78, 0.80, "Handshake.py",
        "Calibrated MFLOPS\n& RAM Cap Constraint", fc="#FFF8E1", ec="#B26A00")
    box(2.40, 3.40, 1.78, 0.80, "AITrainer.py",
        "Largest-Remainder Split\nCouncil | FedAvg | Recovery", fc="#EDE7F6", ec="#5E35B1")
    box(0.42, 2.28, 3.76, 0.80, "Configurable Chunked Streamer",
        "upload_file_in_chunks() | Parallel Fault-Aware Dispatch", fc="#E3EFFD", ec="#1D4E89")
    box(0.42, 0.62, 3.76, 1.32, "Trained_Models/ (Git-Ignored)",
        "Val-Weighted Council Aggregation / Iterative FedAvg\n-> council_model.py, fedavg_model.py, .json Weights", fc="#E8F5E9", ec="#2E7D32")

    box(5.82, 4.48, 3.76, 0.78, "ThreadedXMLRPCServer (:8000)",
        "HMAC Nonce/Replay Verify | ping() | Outbound Stats", fc="#E8F5E9", ec="#2E7D32")
    box(5.82, 3.40, 1.76, 0.80, "upload_chunk()",
        "SHA-256 Integrity\nImmediate [QUEUE +1]", fc="#E8F5E9", ec="#2E7D32")
    box(7.82, 3.40, 1.76, 0.80, "Temp_Jobs/",
        "Basename-Sanitized\nShards & Val Splits", fc="#FFF3E0", ec="#E65100")
    box(5.82, 2.28, 3.76, 0.80, "FIFO job_queue & Worker Pool",
        "max_concurrent_jobs (Default 1) | Non-Blocking I/O", fc="#E8F5E9", ec="#2E7D32")
    box(5.82, 0.62, 3.76, 1.32, "Subprocess Executor (ai_script.py / Handshake)",
        "Multi-Thread NumPy (Linear, Logistic, 2-Layer MLP)\nTrain + Val-Only Eval (Zero Test Leakage) -> JSON", fc="#EDE7F6", ec="#5E35B1")

    arr = dict(arrowstyle="-|>,head_width=0.22,head_length=0.32", lw=1.2, color="#34495E")
    ax.annotate("", xy=(1.31, 4.22), xytext=(1.31, 4.46), arrowprops=arr)
    ax.annotate("", xy=(3.29, 4.22), xytext=(3.29, 4.46), arrowprops=arr)
    ax.annotate("", xy=(1.31, 3.10), xytext=(1.31, 3.38), arrowprops=arr)
    ax.annotate("", xy=(3.29, 3.10), xytext=(3.29, 3.38), arrowprops=arr)

    ax.annotate("", xy=(5.80, 4.86), xytext=(4.20, 2.75),
                arrowprops=dict(arrowstyle="-|>,head_width=0.24,head_length=0.34", lw=1.5, color="#1D4E89",
                                connectionstyle="arc3,rad=-0.12"))
    ax.text(5.0, 4.15, "HTTP/XML-RPC\nSigned Chunks +\nexecute_job()", ha="center", va="center",
            fontsize=7.0, fontweight="bold", color="#1D4E89",
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#B0C4DE", lw=0.8))

    ax.annotate("", xy=(4.20, 1.28), xytext=(5.80, 1.28),
                arrowprops=dict(arrowstyle="-|>,head_width=0.24,head_length=0.34", lw=1.5, color="#2E7D32"))
    ax.text(5.0, 1.65, "Specs / Local Weights\nJSON Response", ha="center", va="center",
            fontsize=7.0, fontweight="bold", color="#1B5E20",
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#A5D6A7", lw=0.8))

    ax.annotate("", xy=(6.70, 4.22), xytext=(6.70, 4.46), arrowprops=arr)
    ax.annotate("", xy=(7.80, 3.80), xytext=(7.60, 3.80), arrowprops=arr)
    ax.annotate("", xy=(6.70, 3.10), xytext=(6.70, 3.38), arrowprops=arr)
    ax.annotate("", xy=(7.70, 1.96), xytext=(7.70, 2.26), arrowprops=arr)

    plt.tight_layout(pad=0.3)
    plt.savefig(os.path.join(FIG_DIR, "system_architecture.png"), dpi=300)
    plt.close(fig)


def plot_handshake_and_makespan(res):
    plt.rcParams.update({"font.size": 8.4, "axes.edgecolor": "#444444", "axes.linewidth": 0.8})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.8, 3.7), dpi=300, constrained_layout=True)

    # Panel (a): Normalized predictor vs actual sustained MLP throughput across 1..16 cores
    s1 = res["suite1_handshake"]
    rows = s1["affinity_scaling"]
    cores = np.array([r["cores"] for r in rows])
    actual = np.array([r["actual_samples_per_sec"]["mean"] for r in rows])
    actual_norm = actual / actual[0]

    calib = np.array([r["sustained_mflops"]["mean"] for r in rows])
    calib_norm = calib / calib[0]
    legacy = np.array([r["legacy_score"]["mean"] for r in rows])
    legacy_norm = legacy / legacy[0]
    cores_norm = cores / cores[0]

    corr = s1["correlations"]
    ax1.plot(cores, actual_norm, "o-", color="#111111", lw=2.2, ms=5.5, label="Measured MLP Speedup (Ground Truth)")
    ax1.plot(cores, calib_norm, "s--", color="#1D4E89", lw=1.9, ms=5.0,
             label=f"Calibrated MFLOPS ($R^2={corr['calibrated_mflops']['r2']:.3f}$)")
    ax1.plot(cores, legacy_norm, "^:", color="#E15759", lw=1.6, ms=4.8,
             label=f"Legacy Formula ($R^2={corr['legacy_formula']['r2']:.3f}$)")
    ax1.plot(cores, cores_norm, "d:", color="#7F8C8D", lw=1.4, ms=4.3,
             label=f"Raw Core Count ($R^2={corr['cores_only']['r2']:.3f}$)")

    ax1.set_xlabel("OS-Pinned Logical Cores")
    ax1.set_ylabel("Speedup Relative to 1-Core Worker")
    ax1.set_title("(a) Capability Predictor Calibration vs. MLP Throughput", fontweight="bold", fontsize=9.0)
    ax1.set_xticks(cores)
    ax1.grid(True, linestyle=":", alpha=0.5)
    ax1.legend(loc="upper left", fontsize=6.9, frameon=True)

    # Panel (b): Measured Multi-Process Wall-Clock Makespan (Mean +- 95% CI)
    s2 = res["suite2_makespan"]["clusters"]
    c_names = ["2-Node", "3-Node", "4-Node"]
    strats = [("equal", "Equal ($N/K$)", "#7F8C8D"),
              ("cores", "Cores-Only", "#F28E2B"),
              ("legacy", "Legacy Formula", "#E15759"),
              ("calibrated", "Calibrated (Ours)", "#1D4E89")]
    x = np.arange(len(c_names))
    w = 0.19

    max_y = 0.0
    for idx, (sk, lbl, col) in enumerate(strats):
        means = [s2[c][sk]["wall_s"]["mean"] for c in c_names]
        ci95s = [s2[c][sk]["wall_s"]["ci95"] for c in c_names]
        max_y = max(max_y, max(m + ci for m, ci in zip(means, ci95s)))
        bars = ax2.bar(x + (idx - 1.5) * w, means, width=w, yerr=ci95s, capsize=2.5,
                       label=lbl, color=col, edgecolor="#222222", lw=0.6, error_kw=dict(lw=0.9))
        for b, m, ci in zip(bars, means, ci95s):
            ax2.text(b.get_x() + b.get_width() / 2, m + ci + max_y * 0.025, f"{m:.2f}",
                     ha="center", va="bottom", fontsize=5.8, rotation=90)

    ax2.set_xticks(x)
    ax2.set_xticklabels(c_names)
    ax2.set_ylabel("Measured Cluster Makespan (s, Mean $\\pm$ 95% CI)")
    ax2.set_title("(b) Real Multi-Worker Wall-Clock Makespan", fontweight="bold", fontsize=9.0)
    ax2.set_ylim(0, max_y * 1.28)
    ax2.grid(True, axis="y", linestyle=":", alpha=0.5)
    ax2.legend(loc="upper right", fontsize=6.9, frameon=True, ncol=2)

    plt.savefig(os.path.join(FIG_DIR, "handshake_and_makespan.png"), dpi=300)
    plt.close(fig)


def plot_baselines_and_convergence(res):
    plt.rcParams.update({"font.size": 8.4, "axes.edgecolor": "#444444", "axes.linewidth": 0.8})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.8, 3.7), dpi=300, constrained_layout=True)

    # Panel (a): 6-Baseline MLP Held-Out Test Accuracy under IID vs Non-IID
    mlp_res = res["suite3_ml_baselines"]["baselines"]["nonlinear_mlp"]
    methods = [
        ("centralized", "Centralized"),
        ("equal", "1-Shot Equal"),
        ("sample", "1-Shot Sample"),
        ("val_sample", "1-Shot Val+Smp"),
        ("softmax_val", "1-Shot Softmax"),
        ("fedavg", "Iter. FedAvg"),
    ]
    x = np.arange(len(methods))
    w = 0.35
    iid_m = [mlp_res["iid"][m]["primary_pct"]["mean"] for m, _ in methods]
    iid_sd = [mlp_res["iid"][m]["primary_pct"]["sd"] for m, _ in methods]
    non_m = [mlp_res["non_iid"][m]["primary_pct"]["mean"] for m, _ in methods]
    non_sd = [mlp_res["non_iid"][m]["primary_pct"]["sd"] for m, _ in methods]

    b1 = ax1.bar(x - w / 2, iid_m, width=w, yerr=iid_sd, capsize=2.5, label="IID Shards", color="#1D4E89", edgecolor="#222222", lw=0.6)
    b2 = ax1.bar(x + w / 2, non_m, width=w, yerr=non_sd, capsize=2.5, label="Non-IID Shards", color="#E15759", edgecolor="#222222", lw=0.6)

    for bars, sds in ((b1, iid_sd), (b2, non_sd)):
        for bar, sd_v in zip(bars, sds):
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + sd_v + 1.4, f"{h:.1f}",
                     ha="center", va="bottom", fontsize=6.0, rotation=90)

    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in methods], rotation=22, ha="right", fontsize=7.4)
    ax1.set_ylabel("Held-Out Test Accuracy (%, Mean $\\pm$ SD)")
    ax1.set_title("(a) Nonlinear 2-Layer MLP: IID vs. Non-IID", fontweight="bold", fontsize=9.0)
    ax1.set_ylim(35, 108)
    ax1.grid(True, axis="y", linestyle=":", alpha=0.5)
    ax1.legend(loc="lower left", fontsize=7.2, frameon=True)

    # Panel (b): Per-Worker Unequal Shard Convergence vs Centralized & FedAvg (MLP Non-IID / IID)
    curves = res["suite3_ml_baselines"]["convergence_curves"]
    w_curves = res["suite3_ml_baselines"]["worker_shard_curves"]

    c_iid = curves["nonlinear_mlp_iid"]["centralized_epochs"]
    ep_axis = np.arange(1, len(c_iid) + 1)
    ax2.plot(ep_axis, c_iid, color="#111111", lw=2.0, label="Centralized (6,000 rows)")

    w_colors = ["#4E79A7", "#59A14F", "#F28E2B", "#B07AA1"]
    for (wname, whist), col in zip(w_curves.items(), w_colors):
        short = wname.replace("_", " (") + ")"
        ax2.plot(np.arange(1, len(whist) + 1), whist, lw=1.2, ls="--", color=col, label=short)

    # Overlay Iterative FedAvg rounds mapped to cumulative local epochs
    fed_iid = curves["nonlinear_mlp_iid"]["fedavg_rounds"]
    fed_non = curves["nonlinear_mlp_non_iid"]["fedavg_rounds"]
    ep_per_r_iid = max(1, len(c_iid) // max(1, len(fed_iid)))
    ep_per_r_non = max(1, len(c_iid) // max(1, len(fed_non)))
    ax2.plot([r["round"] * ep_per_r_iid for r in fed_iid], [r["val_loss"] for r in fed_iid],
             "o-", color="#2E7D32", lw=1.6, ms=3.4, label="FedAvg Val Loss (IID)")
    ax2.plot([r["round"] * ep_per_r_non for r in fed_non], [r["val_loss"] for r in fed_non],
             "s-", color="#C62828", lw=1.6, ms=3.4, label="FedAvg Val Loss (Non-IID)")

    ax2.set_xlabel("Effective Training Epoch")
    ax2.set_ylabel("Binary Cross-Entropy Loss")
    ax2.set_title("(b) Worker Shard, Centralized, & FedAvg Convergence", fontweight="bold", fontsize=9.0)
    ax2.grid(True, linestyle=":", alpha=0.5)
    ax2.legend(loc="lower left", fontsize=6.2, frameon=True, ncol=1, framealpha=0.92)

    plt.savefig(os.path.join(FIG_DIR, "baselines_and_convergence.png"), dpi=300)
    plt.close(fig)


def plot_scalability_and_network(res):
    plt.rcParams.update({"font.size": 8.4, "axes.edgecolor": "#444444", "axes.linewidth": 0.8})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.8, 3.6), dpi=300, constrained_layout=True)

    s4 = res["suite4_system_and_network"]
    # Panel (a): Loopback XML-RPC vs Raw TCP Throughput
    xvt = s4["xml_vs_tcp"]
    sizes = ["1MB", "5MB", "10MB"]
    x = np.arange(len(sizes))
    w = 0.34
    xml_m = [xvt[s]["xmlrpc_mbps"]["mean"] for s in sizes]
    xml_sd = [xvt[s]["xmlrpc_mbps"]["sd"] for s in sizes]
    tcp_m = [xvt[s]["raw_tcp_mbps"]["mean"] for s in sizes]
    tcp_sd = [xvt[s]["raw_tcp_mbps"]["sd"] for s in sizes]

    b1 = ax1.bar(x - w / 2, xml_m, width=w, yerr=xml_sd, capsize=2.5, label="GridApp XML-RPC (1 MB Chunks)", color="#1D4E89", edgecolor="#222222", lw=0.6)
    b2 = ax1.bar(x + w / 2, tcp_m, width=w, yerr=tcp_sd, capsize=2.5, label="Raw TCP Socket (Loopback)", color="#59A14F", edgecolor="#222222", lw=0.6)

    ax1.set_yscale("log")
    for bars, sds in ((b1, xml_sd), (b2, tcp_sd)):
        for bar, sd_v in zip(bars, sds):
            h = bar.get_height()
            lbl = f"{h/1000:.1f}k" if h >= 1000 else f"{h:.0f}"
            ax1.text(bar.get_x() + bar.get_width() / 2, (h + sd_v) * 1.18, lbl,
                     ha="center", va="bottom", fontsize=6.6)

    ax1.set_xticks(x)
    ax1.set_xticklabels(sizes)
    ax1.set_ylabel("Loopback Throughput (Mbps, Log Scale)")
    ax1.set_title("(a) Loopback XML-RPC vs. Raw TCP Streaming", fontweight="bold", fontsize=9.0)
    max_top = max(m + s for m, s in zip(tcp_m, tcp_sd))
    ax1.set_ylim(50, max_top * 5.0)
    ax1.grid(True, axis="y", which="both", linestyle=":", alpha=0.45)
    ax1.legend(loc="upper left", fontsize=7.0, frameon=True)

    # Panel (b): Worker Scalability K = 1..8
    sc = s4["scalability"]
    Ks = [r["K"] for r in sc]
    tot_w = [r["total_wall_s"]["mean"] for r in sc]
    tot_ci = [r["total_wall_s"]["ci95"] for r in sc]
    up_w = [r["max_upload_s"]["mean"] for r in sc]
    ex_w = [r["max_exec_s"]["mean"] for r in sc]

    ax2.errorbar(Ks, tot_w, yerr=tot_ci, fmt="o-", color="#111111", lw=2.0, capsize=3, label="Total Cluster Wall Time")
    ax2.plot(Ks, ex_w, "s--", color="#1D4E89", lw=1.6, label="Max Worker Exec Time")
    ax2.plot(Ks, up_w, "^:", color="#E15759", lw=1.6, label="Max Chunk Upload Time")

    for k, tw, ci_v in zip(Ks, tot_w, tot_ci):
        ax2.text(k, tw + ci_v + max(tot_w) * 0.035, f"{tw:.2f}s", ha="center", va="bottom", fontsize=6.8)

    ax2.set_xticks(Ks)
    ax2.set_xlabel("Number of Concurrent Worker Processes ($K$)")
    ax2.set_ylabel("Wall-Clock Time (s, Mean $\\pm$ 95% CI)")
    ax2.set_title("(b) Single-Host Multi-Process Scalability ($N=40\\text{k}$)", fontweight="bold", fontsize=9.0)
    ax2.set_ylim(0, max(tot_w) * 1.25)
    ax2.grid(True, linestyle=":", alpha=0.5)
    ax2.legend(loc="upper right", fontsize=7.0, frameon=True)

    plt.savefig(os.path.join(FIG_DIR, "scalability_and_network.png"), dpi=300)
    plt.close(fig)


def plot_ablation_and_fault(res):
    plt.rcParams.update({"font.size": 8.4, "axes.edgecolor": "#444444", "axes.linewidth": 0.8})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.8, 3.6), dpi=300, constrained_layout=True)

    # Panel (a): Corrupted-worker robustness across weight floor epsilon_min
    sens = res["suite3_ml_baselines"]["weight_sensitivity"]
    floors = ["0.0", "0.01", "0.05", "0.1"]
    x = np.arange(len(floors))
    w = 0.25

    smp = [sens[f]["corrupted_sample_acc"]["mean"] for f in floors]
    vsm = [sens[f]["corrupted_val_sample_acc"]["mean"] for f in floors]
    sfx = [sens[f]["corrupted_softmax_acc"]["mean"] for f in floors]

    b1 = ax1.bar(x - w, smp, width=w, label="Sample-Weighted", color="#E15759", edgecolor="#222222", lw=0.6)
    b2 = ax1.bar(x, vsm, width=w, label="Val+Sample Council", color="#1D4E89", edgecolor="#222222", lw=0.6)
    b3 = ax1.bar(x + w, sfx, width=w, label="Softmax-Val Council", color="#2E7D32", edgecolor="#222222", lw=0.6)

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.1f}",
                     ha="center", va="bottom", fontsize=6.0)

    ax1.set_xticks(x)
    ax1.set_xticklabels([f"$\\epsilon_{{\\min}}={f}$" for f in floors])
    ax1.set_ylabel("Held-Out Test Accuracy (%)")
    ax1.set_title("(a) Corrupted-Worker Robustness (IID MLP, 47% Poisoned)", fontweight="bold", fontsize=8.8)
    ax1.set_ylim(35, 112)
    ax1.grid(True, axis="y", linestyle=":", alpha=0.5)
    ax1.legend(loc="upper right", fontsize=6.6, frameon=True, ncol=2)

    # Panel (b): FIFO Queue vs Concurrent Execution & Fault Recovery
    qb = res["suite4_system_and_network"]["queue_vs_concurrency"]
    fi = res["suite4_system_and_network"]["fault_injection"]
    q_keys = ["concurrency_1", "concurrency_2", "concurrency_4"]
    q_lbls = ["FIFO ($C=1$)", "Pool ($C=2$)", "Pool ($C=4$)"]
    batch_m = [qb[k]["batch_wall_s"]["mean"] for k in q_keys]
    batch_sd = [qb[k]["batch_wall_s"]["sd"] for k in q_keys]
    maxjob_m = [qb[k]["max_job_wait_plus_exec_s"]["mean"] for k in q_keys]

    xq = np.arange(len(q_keys))
    wq = 0.34
    bq1 = ax2.bar(xq - wq / 2, batch_m, width=wq, yerr=batch_sd, capsize=2.5, label="4-Job Batch Wall Time", color="#1D4E89", edgecolor="#222222", lw=0.6)
    bq2 = ax2.bar(xq + wq / 2, maxjob_m, width=wq, label="Max Wait+Exec per Job", color="#F28E2B", edgecolor="#222222", lw=0.6)

    for bar, sd_v in zip(bq1, batch_sd):
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + sd_v + max(batch_m) * 0.025, f"{h:.2f}s",
                 ha="center", va="bottom", fontsize=6.6)
    for bar in bq2:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + max(batch_m) * 0.025, f"{h:.2f}s",
                 ha="center", va="bottom", fontsize=6.6)

    ax2.set_xticks(xq)
    ax2.set_xticklabels(q_lbls)
    ax2.set_ylabel("Completion Time (s)")
    ax2.set_title("(b) Worker Queue Concurrency & Fault Recovery", fontweight="bold", fontsize=9.0)
    ax2.set_ylim(0, max(batch_m) * 1.32)
    ax2.grid(True, axis="y", linestyle=":", alpha=0.5)
    ax2.legend(loc="upper right", fontsize=6.9, frameon=True)

    ax2.text(0.98, 0.62,
             f"Live Crash Recovery (n=5):\n100% Recovered in {fi['recovery_s']['mean']:.2f}s\n"
             f"Test Acc: {fi['recovered_test_acc_pct']['mean']:.1f}%",
             transform=ax2.transAxes, ha="right", va="center", fontsize=6.8,
             bbox=dict(boxstyle="round,pad=0.3", fc="#E8F5E9", ec="#2E7D32", lw=0.9))

    plt.savefig(os.path.join(FIG_DIR, "ablation_and_fault.png"), dpi=300)
    plt.close(fig)


def main():
    with open(os.path.join(BENCH_DIR, "results.json"), "r", encoding="utf-8") as f:
        res = json.load(f)
    plot_architecture()
    plot_handshake_and_makespan(res)
    plot_baselines_and_convergence(res)
    plot_scalability_and_network(res)
    plot_ablation_and_fault(res)
    print("Generated all 5 IEEE figures inside Docs/figures/")


if __name__ == "__main__":
    main()
