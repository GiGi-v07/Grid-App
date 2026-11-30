# Reproducibility & Benchmark Package (`Docs/benchmarks/`)

This directory contains all dataset generators, experimental runners, raw benchmark outputs (`results.json`), and plotting scripts used to produce every quantitative result and figure in `Docs/main.tex`.

## Environment Tested
- **Host Machine:** HP OMEN by HP Gaming Laptop 16-wd0xxx
- **CPU:** 13th Gen Intel Core i7-13620H (16 logical processors)
- **Memory:** 15.70 GB physical RAM
- **Operating System:** Windows 11 (10.0.26200, AMD64)
- **Python / NumPy / Matplotlib:** Python 3.13.7, NumPy 2.5.3, Matplotlib 3.11.2

## Scripts
1. `datasets.py`: Deterministic generators (`seed` controlled) for 10-feature Linear Regression ($\sigma \in \{0.1, 0.5, 1.5\}$), Binary Logistic Regression, and Nonlinear 2-Layer MLP Classification, with strict 60% / 20% / 20% Train / Validation / Held-Out Test splitting and IID / Non-IID shard partitioners.
2. `run_all_experiments.py`: Executes Suites 1–4 (Handshake stability & cross-core correlation, affinity-pinned multi-worker wall-clock makespan & RAM constraint ablations, 6-baseline ML evaluations across 10 seeds, loopback transport vs. raw TCP, chunk-size sweep, $K=1\dots 8$ scalability, FIFO vs. concurrency, live fault-injection recovery, and HMAC-SHA256 overhead) and saves `results.json`.
3. `generate_figures.py`: Generates all 5 300-DPI IEEE PNG figures in `Docs/figures/` directly from `results.json`.
4. `run_physical_lan_bench.py`: 1-command harness to replicate multi-laptop and cross-OS (Windows/Linux) LAN throughput and wall-clock makespan experiments across physical devices on a shared Wi-Fi or Ethernet network.

## Reproduction Commands
```powershell
# Run full single-host multi-process experimental suite (~2 min)
python Docs/benchmarks/run_all_experiments.py

# Regenerate all 5 publication figures in Docs/figures/
python Docs/benchmarks/generate_figures.py

# Optional: Run on physical LAN laptops (start workers on each machine first)
# Worker machine(s): python GridApp.py --worker 8000 1
# Master machine:    python Docs/benchmarks/run_physical_lan_bench.py 192.168.1.101 192.168.1.102
```

## Optional Security Configuration
Set `GRIDAPP_AUTH_KEY` on Master and all Workers to enforce timestamped, nonce-protected HMAC-SHA256 request verification:
```powershell
$env:GRIDAPP_AUTH_KEY = "your-shared-secret"
python GridApp.py
```
