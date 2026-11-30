import os
import json
import uuid
import time
import math
import random
import threading as thread
import xmlrpc.client as Client

try:
    import numpy as np
except ImportError:
    np = None

from ai_script import (
    load_data,
    init_model_params,
    evaluate_params,
    serialize_params,
    generate_standalone_model_script,
)


# ==============================================================================
# WORKLOAD ALLOCATION (RAM-CONSTRAINED LARGEST-REMAINDER PARTITIONING)
# ==============================================================================

def _score_for_strategy(sp_info, strategy="calibrated"):
    """Extracts the worker weight score for a given allocation strategy."""
    if strategy == "equal":
        return 1.0
    if not sp_info:
        return 1.0
    if strategy == "cores":
        return max(1.0, float(sp_info.get("cores", 1)))
    if strategy == "legacy":
        if "legacy_spec_score" in sp_info:
            return max(1.0, float(sp_info["legacy_spec_score"]))
        c = float(sp_info.get("cores", 1))
        m = float(sp_info.get("avail_ram_gb", 2.0))
        p = float(sp_info.get("cpu_mops", 10.0))
        return max(1.0, 2.5 * c + 1.5 * m + 0.5 * p)
    # Default: calibrated sustained multi-core compute throughput
    return max(1.0, float(sp_info.get("sustained_mflops", sp_info.get("spec_score", 1.0))))


def allocate_shards(total_rows, worker_ips, wkr_specs=None, strategy="calibrated",
                    bytes_per_row=2048, ram_safety=0.7, ram_caps=None):
    """
    RAM-Constrained Largest-Remainder (Hamilton) Workload Allocation Algorithm.

    Guarantees:
      1. Conservation: sum(N_i) == total_rows
      2. Non-emptiness: N_i >= 1 for every admitted worker (when total_rows >= K)
      3. Memory Safety: N_i <= C_mem_i for every worker (unless cluster aggregate
         capacity is insufficient, in which case ValueError is raised)
      4. Minimum rounding distortion relative to ideal shares total_rows * S_i / sum(S_k)

    Returns (allocations_dict, scores_dict, caps_dict).
    """
    worker_list = list(worker_ips)
    k = len(worker_list)
    if k == 0:
        raise ValueError("Cannot allocate shards to zero workers.")
    if total_rows < k:
        raise ValueError(f"Dataset size ({total_rows}) is smaller than worker count ({k}).")

    wkr_specs = wkr_specs or {}
    ram_caps = ram_caps or {}

    scores = {}
    caps = {}
    for ip in worker_list:
        sp = wkr_specs.get(ip, {})
        scores[ip] = _score_for_strategy(sp, strategy=strategy)
        if ip in ram_caps:
            caps[ip] = max(1, int(ram_caps[ip]))
        elif sp and "avail_ram_gb" in sp:
            avail_bytes = float(sp["avail_ram_gb"]) * (1024 ** 3) * ram_safety
            caps[ip] = max(1, int(avail_bytes // max(1, bytes_per_row)))
        else:
            caps[ip] = total_rows

    if sum(caps.values()) < total_rows:
        raise ValueError(
            f"Aggregate worker RAM capacity ({sum(caps.values())} rows) is below "
            f"dataset size ({total_rows} rows)."
        )

    # Start with minimum 1 row per worker, then distribute remaining rows iteratively
    alloc = {ip: 1 for ip in worker_list}
    remaining = total_rows - k
    unlocked = [ip for ip in worker_list if alloc[ip] < caps[ip]]

    while remaining > 0 and unlocked:
        sub_total = sum(scores[ip] for ip in unlocked)
        quotas = {ip: remaining * (scores[ip] / sub_total) for ip in unlocked}
        floors = {ip: min(caps[ip] - alloc[ip], int(math.floor(quotas[ip]))) for ip in unlocked}

        assigned_this_round = sum(floors.values())
        for ip in unlocked:
            alloc[ip] += floors[ip]
        remaining -= assigned_this_round

        # Distribute leftover rows by Largest Remainder among workers still below cap
        eligible = [ip for ip in unlocked if alloc[ip] < caps[ip]]
        if remaining > 0 and eligible:
            # Sort descending by fractional remainder, breaking ties by score then IP
            eligible.sort(
                key=lambda ip: (quotas[ip] - math.floor(quotas[ip]), scores[ip], ip),
                reverse=True,
            )
            progress = 0
            for ip in eligible:
                if remaining == 0:
                    break
                if alloc[ip] < caps[ip]:
                    alloc[ip] += 1
                    remaining -= 1
                    progress += 1
            if progress == 0 and assigned_this_round == 0:
                break

        unlocked = [ip for ip in worker_list if alloc[ip] < caps[ip]]

    return alloc, scores, caps


# ==============================================================================
# SCRIPT PREPARATION, PARSING, & STANDALONE ARTIFACT GENERATION
# ==============================================================================

def _build_worker_script(base_script_path, remote_data_filename, remote_val_filename,
                         learning_rate, local_temp_path, epochs=200, model_type="linear",
                         init_weights_ref="", seed=42):
    """
    Injects worker-specific training configuration into a temporary copy of
    `ai_script.py`, strictly passing ONLY training shard and validation set
    (never exposing the held-out test set to workers).
    """
    with open(base_script_path, "r", encoding="utf-8") as f:
        code = f.read()

    overrides = (
        f"\n# --- Worker-Specific Overrides Injected by AITrainer ---\n"
        f"DEFAULT_DATA_FILE = {repr(remote_data_filename)}\n"
        f"DEFAULT_VAL_FILE = {repr(remote_val_filename)}\n"
        f"DEFAULT_TEST_FILE = ''\n"
        f"DEFAULT_LEARNING_RATE = {float(learning_rate)}\n"
        f"DEFAULT_EPOCHS = {int(epochs)}\n"
        f"MODEL_TYPE = {repr(model_type)}\n"
        f"INIT_WEIGHTS_JSON = {repr(init_weights_ref)}\n"
        f"SEED = {int(seed)}\n"
        f"SAVE_LOCAL_ARTIFACTS = False\n"
    )

    if "if __name__ ==" in code:
        parts = code.rsplit("if __name__ ==", 1)
        modified_code = parts[0] + overrides + "\nif __name__ ==" + parts[1]
    else:
        modified_code = code + overrides

    with open(local_temp_path, "w", encoding="utf-8") as f:
        f.write(modified_code)


def _extract_model_result(worker_output):
    """Extracts the `MODEL_RESULT_JSON:{...}` dictionary from worker stdout."""
    marker = "MODEL_RESULT_JSON:"
    clean_lines = []
    model_data = None
    for line in worker_output.splitlines():
        if line.strip().startswith(marker):
            raw_json = line.strip()[len(marker):]
            try:
                model_data = json.loads(raw_json)
            except Exception:
                pass
        else:
            clean_lines.append(line)
    return "\n".join(clean_lines), model_data


def _sanitize_name(value):
    return str(value).replace(".", "_").replace(":", "_").replace("-", "neg")


def _default_proxy_fn(ip, timeout=60.0):
    endpoint = str(ip).strip()
    url = f"http://{endpoint}" if ":" in endpoint else f"http://{endpoint}:8000"
    return Client.ServerProxy(url, allow_none=True)


def _lines_to_arrays(lines):
    xs, ys = [], []
    for line in lines:
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        vals = [float(v) for v in s.split(",")]
        if len(vals) >= 2:
            xs.append(vals[:-1])
            ys.append(vals[-1])
    return xs, ys


def _model_dict_to_params(m, model_type="linear"):
    if model_type in ("linear", "logistic"):
        w = m.get("weights")
        if w is None:
            w = [m.get("w1", 0.0), m.get("w2", 0.0)]
        return {"w": np.array(w, dtype=np.float64), "bias": float(m.get("bias", 0.0))}
    return {
        "W1": np.array(m["W1"], dtype=np.float64),
        "b1": np.array(m["b1"], dtype=np.float64),
        "W2": np.array(m["W2"], dtype=np.float64),
        "b2": float(m["b2"]),
    }


def aggregate_member_models(members, model_type="linear"):
    """Computes weighted average parameters across a list of member model dicts."""
    total_w = sum(m["weight"] for m in members)
    if model_type in ("linear", "logistic"):
        d = len(members[0]["weights"])
        avg_w = [
            sum(m["weights"][j] * m["weight"] for m in members) / total_w
            for j in range(d)
        ]
        avg_b = sum(m["bias"] * m["weight"] for m in members) / total_w
        out = {"weights": [round(float(v), 8) for v in avg_w], "bias": round(float(avg_b), 8)}
        if d >= 2:
            out["w1"] = out["weights"][0]
            out["w2"] = out["weights"][1]
        return out

    # 2-Layer MLP weighted parameter averaging
    W1 = sum(np.array(m["W1"], dtype=np.float64) * m["weight"] for m in members) / total_w
    b1 = sum(np.array(m["b1"], dtype=np.float64) * m["weight"] for m in members) / total_w
    W2 = sum(np.array(m["W2"], dtype=np.float64) * m["weight"] for m in members) / total_w
    b2 = sum(float(m["b2"]) * m["weight"] for m in members) / total_w
    return serialize_params({"W1": W1, "b1": b1, "W2": W2, "b2": b2}, model_type="mlp")


def compute_council_weights(valid_models, total_train_rows, model_type="linear",
                            agg_mode="val_sample", min_weight=0.01):
    """
    Computes aggregation weights for non-divergent worker models strictly using
    validation performance (never test set metrics):
      - "equal"      : uniform weight 1.0
      - "sample"     : N_i / N_train
      - "val_sample" : max(min_weight, (N_i / N_train) * max(0.1, Q_val_i))
      - "softmax_val": softmax(Q_val_i / 0.1) * (N_i / N_train)
    where Q_val_i = clip(val_r2, 0.0, 1.0) for regression or val_acc for classification.
    """
    if not valid_models:
        return []

    raw_scores = []
    for m in valid_models:
        q_val = float(m.get("val_r2", 0.0)) if model_type == "linear" else float(m.get("val_acc", 0.0))
        q_val = max(0.0, min(1.0, q_val))
        raw_scores.append(q_val)

    if agg_mode == "softmax_val":
        max_q = max(raw_scores)
        exps = [math.exp((q - max_q) / 0.1) for q in raw_scores]
        sum_exp = sum(exps) or 1.0
        soft_q = [e / sum_exp for e in exps]
    else:
        soft_q = raw_scores

    members = []
    for idx, m in enumerate(valid_models):
        sample_share = max(1, int(m.get("train_samples", 1))) / max(1, total_train_rows)
        if agg_mode == "equal":
            w = 1.0
        elif agg_mode == "sample":
            w = max(min_weight, sample_share)
        elif agg_mode == "softmax_val":
            w = max(min_weight, sample_share * soft_q[idx])
        else:  # "val_sample"
            w = max(min_weight, sample_share * max(0.1, raw_scores[idx]))

        entry = {
            "worker_ip": m["worker_ip"],
            "spec_score": m.get("spec_score", 1.0),
            "train_samples": m["train_samples"],
            "val_loss": m.get("val_loss", 0.0),
            "val_r2": m.get("val_r2", 0.0),
            "val_acc": m.get("val_acc", 0.0),
            "weight": round(w, 6),
        }
        if model_type in ("linear", "logistic"):
            w_list = m.get("weights") or [m.get("w1", 0.0), m.get("w2", 0.0)]
            entry["weights"] = w_list
            entry["bias"] = m.get("bias", 0.0)
            if len(w_list) >= 2:
                entry["w1"] = w_list[0]
                entry["w2"] = w_list[1]
        else:
            entry["W1"] = m["W1"]
            entry["b1"] = m["b1"]
            entry["W2"] = m["W2"]
            entry["b2"] = m["b2"]
        members.append(entry)
    return members


def generate_council_script(output_path, council_members, consensus_params, ensemble_metrics,
                            test_samples, model_type="linear"):
    """Generates standalone runnable `council_model.py` supporting linear/logistic/MLP."""
    sample_tuples = []
    for s in test_samples:
        feats = s.get("features") or [s.get("x1", 0.0), s.get("x2", 0.0)]
        sample_tuples.append((feats, s.get("actual", 0.0)))

    script_content = f'''"""
Standalone Council of AIs - Ensemble Model Script ({model_type})
Combines {len(council_members)} distributed worker models.
"""
import sys
import math

MODEL_TYPE = {repr(model_type)}
COUNCIL_MODELS = {repr(council_members)}
TEST_SAMPLES = {repr(sample_tuples)}


def _predict_member(member, feats):
    if MODEL_TYPE in ("linear", "logistic"):
        z = sum(w * float(x) for w, x in zip(member["weights"], feats)) + member["bias"]
        if MODEL_TYPE == "logistic":
            z = max(-60.0, min(60.0, z))
            return 1.0 / (1.0 + math.exp(-z))
        return z
    W1, B1, W2, B2 = member["W1"], member["b1"], member["W2"], member["b2"]
    h = [max(0.0, sum(float(feats[i]) * W1[i][j] for i in range(len(feats))) + B1[j]) for j in range(len(B1))]
    logit = max(-60.0, min(60.0, sum(h[j] * W2[j][0] for j in range(len(h))) + B2))
    return 1.0 / (1.0 + math.exp(-logit))


def consult_council(*features, verbose=False):
    feats = [float(v) for v in features]
    weighted_sum = 0.0
    total_weight = 0.0
    preds = []
    for idx, m in enumerate(COUNCIL_MODELS, start=1):
        p = _predict_member(m, feats)
        w = max(0.0001, float(m.get("weight", 1.0)))
        weighted_sum += p * w
        total_weight += w
        preds.append((m["worker_ip"], p))
        if verbose:
            print(f"  [Council Member #{{idx}} ({{m['worker_ip']}})] -> Prediction: {{p:.4f}} (weight={{w:.4f}})")
    return (weighted_sum / total_weight if total_weight > 0 else 0.0), preds


def run_council_verification():
    print("=" * 66)
    print(f"       COUNCIL OF AIs ({{MODEL_TYPE.upper()}}) - ENSEMBLE EXECUTION")
    print("=" * 66)
    for i, (feats, actual) in enumerate(TEST_SAMPLES):
        print(f"\\nSample #{{i + 1}}: Input {{feats}} | Actual: {{actual:.3f}}")
        consensus, _ = consult_council(*feats, verbose=True)
        print(f"  ==> Council Consensus: {{consensus:.4f}}")
    if len(sys.argv) > 1:
        custom = [float(a) for a in sys.argv[1:]]
        consensus, _ = consult_council(*custom, verbose=True)
        print(f"\\nCustom Prediction: {{consensus:.4f}}")


if __name__ == "__main__":
    run_council_verification()
'''
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(script_content)


# ==============================================================================
# FAULT-TOLERANT WORKER DISPATCHER
# ==============================================================================

def _dispatch_ai_worker(ip, base_script_path, data_path, val_path, l_rate, job_label,
                        upload_fn, format_bytes_fn, results_dict, results_lock,
                        epochs=200, model_type="linear", init_weights_path=None,
                        seed=42, proxy_fn=None, auth_secret=None, hmac_fn=None,
                        timeout=60.0, quiet=False):
    """
    Uploads tailored AI script, training shard, validation set, and optional
    initial weights to a worker via `upload_fn` and executes via `execute_job`.
    """
    scriptdir = os.path.dirname(os.path.abspath(base_script_path))
    temp_dir = os.path.join(scriptdir, "Temp_Jobs")
    os.makedirs(temp_dir, exist_ok=True)
    uid = uuid.uuid4().hex[:8]
    job_id = f"job_{uid}"
    remote_job_file = f"temp_job_{uid}.py"
    remote_data_file = f"temp_data_{uid}.txt"
    remote_val_file = f"temp_val_{uid}.txt" if val_path else ""
    remote_weights_file = f"temp_weights_{uid}.json" if init_weights_path else ""
    local_temp_script = os.path.join(temp_dir, f"_local_prep_{uid}.py")

    t_start = time.perf_counter()
    try:
        _build_worker_script(
            base_script_path, remote_data_file, remote_val_file,
            l_rate, local_temp_script, epochs=epochs, model_type=model_type,
            init_weights_ref=remote_weights_file, seed=seed,
        )

        worker = proxy_fn(ip, timeout=timeout) if proxy_fn else _default_proxy_fn(ip, timeout=timeout)
        if not quiet:
            print(f"Uploading AI script and dataset to {ip}...", flush=True)

        t_up0 = time.perf_counter()
        up_kwargs = {"job_id": job_id, "job_name": job_label}
        if auth_secret is not None:
            up_kwargs["auth_secret"] = auth_secret
        if quiet:
            up_kwargs["quiet"] = True

        upload_fn(worker, local_temp_script, remote_job_file, **up_kwargs)
        upload_fn(worker, data_path, remote_data_file, **up_kwargs)
        if val_path:
            upload_fn(worker, val_path, remote_val_file, **up_kwargs)
        if init_weights_path:
            upload_fn(worker, init_weights_path, remote_weights_file, **up_kwargs)
        upload_s = time.perf_counter() - t_up0

        t_call = time.perf_counter()
        if auth_secret and hmac_fn:
            tok = hmac_fn(auth_secret, "execute_job", remote_job_file, job_id)
            raw_response = worker.execute_job(remote_job_file, job_id, tok)
        else:
            raw_response = worker.execute_job(remote_job_file, job_id)
        rt_s = time.perf_counter() - t_call

        if not quiet:
            print(f"[TRANSFER IN ] Received response from {ip} | Size: {format_bytes_fn(len(raw_response))} | Round-Trip: {rt_s:.2f}s", flush=True)

        clean_log, model_info = _extract_model_result(raw_response)
        if not quiet:
            print(f"\n--- Worker Output from {ip} (lr={l_rate}) ---\n{clean_log}", flush=True)

        with results_lock:
            results_dict[ip] = {
                "success": model_info is not None,
                "model": model_info,
                "log": clean_log,
                "learning_rate": l_rate,
                "upload_s": round(upload_s, 4),
                "exec_rt_s": round(rt_s, 4),
                "total_s": round(time.perf_counter() - t_start, 4),
            }
    except Exception as e:
        if not quiet:
            print(f"Error with worker {ip}: {e}", flush=True)
        with results_lock:
            results_dict[ip] = {
                "success": False,
                "model": None,
                "error": str(e),
                "learning_rate": l_rate,
                "total_s": round(time.perf_counter() - t_start, 4),
            }
    finally:
        if os.path.exists(local_temp_script):
            try:
                os.remove(local_temp_script)
            except OSError:
                pass


def _select_healthy_fallback(failed_ip, candidate_ips, wkr_specs, proxy_fn=None, timeout=5.0):
    """Pings surviving workers and picks the highest-spec healthy node for shard recovery."""
    ranked = sorted(
        [ip for ip in candidate_ips if ip != failed_ip],
        key=lambda ip: _score_for_strategy(wkr_specs.get(ip, {}), "calibrated"),
        reverse=True,
    )
    for ip in ranked:
        try:
            p = proxy_fn(ip, timeout=timeout) if proxy_fn else _default_proxy_fn(ip, timeout=timeout)
            resp = p.ping()
            if isinstance(resp, dict) and resp.get("status") == "OK":
                return ip
        except Exception:
            continue
    return None


# ==============================================================================
# MODE 1: MULTIPLE TESTING (Validation-Selected Hyperparameter Sweep)
# ==============================================================================

def multiple_testing(wkr_ips, scriptpath, datapath, upload_fn, format_bytes_fn,
                     lr_map=None, val_path=None, test_path=None, epochs=200,
                     model_type="linear", proxy_fn=None, auth_secret=None, hmac_fn=None,
                     quiet=False):
    """
    Mode 1 - Multiple Testing:
    Trains full models across workers with different learning rates, evaluates
    strictly on the validation split to pick the best model, and evaluates
    generalization once on the held-out test set.
    """
    if not quiet:
        print("\n" + "=" * 66)
        print("   MODE 1: MULTIPLE TESTING (Full Dataset, Validation Selection)")
        print("=" * 66)

    worker_list = list(wkr_ips)
    if lr_map is None:
        lr_map = {}
        for ip in worker_list:
            val = input(f"Learning rate for AI model going to ip_address: {ip}, is: ").strip()
            try:
                lr_map[ip] = float(val) if val else 0.01
            except ValueError:
                lr_map[ip] = 0.01

    scriptdir = os.path.dirname(os.path.abspath(scriptpath))
    temp_dir = os.path.join(scriptdir, "Temp_Jobs")
    models_dir = os.path.join(scriptdir, "Trained_Models")
    os.makedirs(temp_dir, exist_ok=True)
    os.makedirs(models_dir, exist_ok=True)

    # Ensure disjoint Train / Val / Test splits
    with open(datapath, "r", encoding="utf-8") as f:
        valid_lines = [l.strip() for l in f if l.strip() and not l.strip().startswith("#")]

    temp_files = []
    if val_path and os.path.exists(val_path):
        train_file = datapath
        effective_val = val_path
    else:
        rng = random.Random(42)
        shuffled = list(valid_lines)
        rng.shuffle(shuffled)
        v_idx = max(1, int(len(shuffled) * 0.75))
        train_file = os.path.join(temp_dir, f"_mt_train_{uuid.uuid4().hex[:6]}.txt")
        effective_val = os.path.join(temp_dir, f"_mt_val_{uuid.uuid4().hex[:6]}.txt")
        with open(train_file, "w", encoding="utf-8") as tf:
            tf.write("\n".join(shuffled[:v_idx]) + "\n")
        with open(effective_val, "w", encoding="utf-8") as vf:
            vf.write("\n".join(shuffled[v_idx:]) + "\n")
        temp_files.extend([train_file, effective_val])

    results = {}
    results_lock = thread.Lock()
    threads = []
    try:
        for ip in worker_list:
            lr = lr_map[ip]
            t = thread.Thread(
                target=_dispatch_ai_worker,
                args=(ip, scriptpath, train_file, effective_val, lr, f"AI Multi-Test (lr={lr})",
                      upload_fn, format_bytes_fn, results, results_lock),
                kwargs={
                    "epochs": epochs, "model_type": model_type,
                    "proxy_fn": proxy_fn, "auth_secret": auth_secret, "hmac_fn": hmac_fn, "quiet": quiet,
                },
            )
            threads.append(t)
            t.start()
        for t in threads:
            t.join()
    finally:
        for fp in temp_files:
            if os.path.exists(fp):
                try:
                    os.remove(fp)
                except OSError:
                    pass

    # Load held-out test set ONLY now for final evaluation
    test_cand = test_path or os.path.join(scriptdir, "ai_test_data.txt")
    test_x, test_y = load_data(test_cand) if os.path.exists(test_cand) else ([], [])

    best_ip = None
    best_model = None
    for ip in worker_list:
        res = results.get(ip)
        if not res or not res.get("success") or not res.get("model"):
            continue
        m = res["model"]
        m["worker_ip"] = ip
        if not m.get("diverged") and (best_model is None or m["val_loss"] < best_model["val_loss"]):
            best_model = m
            best_ip = ip

        if not m.get("diverged"):
            safe_ip = _sanitize_name(ip)
            safe_lr = _sanitize_name(m["learning_rate"])
            with open(os.path.join(models_dir, f"weights_{safe_ip}_lr_{safe_lr}.json"), "w", encoding="utf-8") as jf:
                json.dump(m, jf, indent=4)
            samples = evaluate_params(test_x, test_y, _model_dict_to_params(m, model_type), model_type)["samples"] if test_y else []
            generate_standalone_model_script(
                os.path.join(models_dir, f"trained_model_{safe_ip}_lr_{safe_lr}.py"), m, samples
            )

    summary = {"best_ip": best_ip, "best_model": best_model, "workers": results}
    if best_model:
        with open(os.path.join(models_dir, "trained_weights.json"), "w", encoding="utf-8") as bf:
            json.dump(best_model, bf, indent=4)
        test_eval = evaluate_params(test_x, test_y, _model_dict_to_params(best_model, model_type), model_type) if test_y else None
        if test_eval:
            summary["test_eval"] = {k: v for k, v in test_eval.items() if k != "samples"}
        generate_standalone_model_script(
            os.path.join(models_dir, "trained_model.py"), best_model, test_eval["samples"] if test_eval else []
        )
        if not quiet:
            print(f"\nBest Validation Model: Worker {best_ip} (lr={best_model['learning_rate']}, Val Loss={best_model['val_loss']:.4f})")
            if test_eval:
                print(f"Final Held-Out Test  : Loss={test_eval['loss']:.4f} | R2/Acc={test_eval['r2_score']:.4f}")
    return summary


# ==============================================================================
# MODE 2: ONE-SHOT HETEROGENEOUS LOCAL TRAINING + COUNCIL AGGREGATION
# ==============================================================================

def data_splitting(wkr_ips, scriptpath, datapath, upload_fn, format_bytes_fn, wkr_specs=None,
                   l_rate=None, val_path=None, test_path=None, epochs=200, model_type="linear",
                   strategy="calibrated", agg_mode="val_sample", min_weight=0.01,
                   non_iid=False, seed=42, ram_caps=None, enable_recovery=True,
                   proxy_fn=None, auth_secret=None, hmac_fn=None, timeout=60.0,
                   save_artifacts=True, quiet=False):
    """
    Mode 2 - One-Shot Heterogeneous Local Training with Validation-Weighted Aggregation:
    1. Allocates shuffled (or non-IID) training data across workers using
       RAM-constrained Largest-Remainder partitioning.
    2. Dispatches local training + validation-only evaluation to all workers in parallel.
       Automatically recovers failed shards onto surviving healthy workers.
    3. Aggregates non-divergent models into a Council of AIs weighted strictly by
       validation metrics & sample share (zero test-set leakage).
    4. Evaluates the final Council once on the held-out test set.
    """
    worker_list = list(wkr_ips)
    num_workers = len(worker_list)
    wkr_specs = wkr_specs or {}

    if l_rate is None:
        lr_input = input("Enter learning rate for Council workers (default 0.01): ").strip()
        try:
            l_rate = float(lr_input) if lr_input else 0.01
        except ValueError:
            l_rate = 0.01

    with open(datapath, "r", encoding="utf-8") as f:
        valid_lines = [l.strip() for l in f if l.strip() and not l.strip().startswith("#")]

    scriptdir = os.path.dirname(os.path.abspath(scriptpath))
    temp_dir = os.path.join(scriptdir, "Temp_Jobs")
    os.makedirs(temp_dir, exist_ok=True)
    temp_files = []

    # Prepare strict disjoint Train / Val / Test splits
    if val_path and os.path.exists(val_path):
        train_lines = list(valid_lines)
        effective_val = val_path
        test_cand = test_path or os.path.join(scriptdir, "ai_test_data.txt")
        test_x, test_y = load_data(test_cand) if os.path.exists(test_cand) else ([], [])
    else:
        rng = random.Random(seed)
        shuffled = list(valid_lines)
        rng.shuffle(shuffled)
        test_cand = test_path or os.path.join(scriptdir, "ai_test_data.txt")
        if os.path.exists(test_cand) and os.path.abspath(datapath) != os.path.abspath(test_cand):
            v_idx = max(num_workers, int(len(shuffled) * 0.75))
            train_lines = shuffled[:v_idx]
            val_lines = shuffled[v_idx:]
            test_x, test_y = load_data(test_cand)
        else:
            t_end = max(num_workers, int(len(shuffled) * 0.6))
            v_end = max(t_end + 1, int(len(shuffled) * 0.8))
            train_lines = shuffled[:t_end]
            val_lines = shuffled[t_end:v_end]
            test_x, test_y = _lines_to_arrays(shuffled[v_end:])

        effective_val = os.path.join(temp_dir, f"_council_val_{uuid.uuid4().hex[:6]}.txt")
        with open(effective_val, "w", encoding="utf-8") as vf:
            vf.write("\n".join(val_lines) + "\n")
        temp_files.append(effective_val)

    # Order training rows: IID shuffled vs Non-IID sorted by target / first feature
    if non_iid:
        train_lines = sorted(train_lines, key=lambda ln: (float(ln.split(",")[-1]), float(ln.split(",")[0])))
    else:
        rng = random.Random(seed)
        rng.shuffle(train_lines)

    total_rows = len(train_lines)
    alloc, scores, caps = allocate_shards(
        total_rows, worker_list, wkr_specs=wkr_specs, strategy=strategy, ram_caps=ram_caps
    )

    if not quiet:
        print("\n" + "=" * 66)
        print(f"   MODE 2: ONE-SHOT COUNCIL ({strategy.upper()} SPLIT -> VAL-WEIGHTED AGG)")
        print("=" * 66)

    shard_paths = {}
    results = {}
    results_lock = thread.Lock()
    threads = []
    t_cluster0 = time.perf_counter()

    try:
        idx_ptr = 0
        for idx, ip in enumerate(worker_list):
            cnt = alloc[ip]
            subset = train_lines[idx_ptr:idx_ptr + cnt]
            idx_ptr += cnt
            part_path = os.path.join(temp_dir, f"_partition_{idx + 1}_{uuid.uuid4().hex[:6]}.txt")
            with open(part_path, "w", encoding="utf-8") as pf:
                pf.write("\n".join(subset) + "\n")
            temp_files.append(part_path)
            shard_paths[ip] = part_path

            share_pct = (cnt / total_rows) * 100.0
            if not quiet:
                print(f"  -> Worker {ip} [Score: {scores[ip]:.1f} | Cap: {caps[ip]}] : {cnt} rows ({share_pct:.1f}%)")

            t = thread.Thread(
                target=_dispatch_ai_worker,
                args=(ip, scriptpath, part_path, effective_val, l_rate,
                      f"Council Part {idx + 1}/{num_workers}", upload_fn, format_bytes_fn, results, results_lock),
                kwargs={
                    "epochs": epochs, "model_type": model_type, "seed": seed,
                    "proxy_fn": proxy_fn, "auth_secret": auth_secret, "hmac_fn": hmac_fn,
                    "timeout": timeout, "quiet": quiet,
                },
            )
            threads.append(t)
            t.start()

        for t in threads:
            t.join()

        # Fault-tolerant shard reassignment if any worker failed or disconnected
        recovery_events = []
        if enable_recovery:
            failed_ips = [ip for ip in worker_list if not results.get(ip, {}).get("success")]
            for f_ip in failed_ips:
                t_rec0 = time.perf_counter()
                backup_ip = _select_healthy_fallback(f_ip, worker_list, wkr_specs, proxy_fn=proxy_fn)
                if backup_ip is not None:
                    if not quiet:
                        print(f"[FAULT RECOVERY] Reassigning shard from failed {f_ip} -> healthy {backup_ip}", flush=True)
                    rec_results = {}
                    _dispatch_ai_worker(
                        backup_ip, scriptpath, shard_paths[f_ip], effective_val, l_rate,
                        f"Recovered Shard ({f_ip})", upload_fn, format_bytes_fn, rec_results, thread.Lock(),
                        epochs=epochs, model_type=model_type, seed=seed,
                        proxy_fn=proxy_fn, auth_secret=auth_secret, hmac_fn=hmac_fn,
                        timeout=timeout, quiet=quiet,
                    )
                    if rec_results.get(backup_ip, {}).get("success"):
                        rec_key = f"{backup_ip}_recovered_{f_ip}"
                        results[rec_key] = rec_results[backup_ip]
                        results[rec_key]["recovered_from"] = f_ip
                        recovery_events.append({
                            "failed_worker": f_ip,
                            "backup_worker": backup_ip,
                            "recovery_s": round(time.perf_counter() - t_rec0, 4),
                            "recovered": True,
                        })
    finally:
        for fp in temp_files:
            if os.path.exists(fp):
                try:
                    os.remove(fp)
                except OSError:
                    pass

    cluster_wall_s = time.perf_counter() - t_cluster0

    valid_models = []
    for k_ip, res in results.items():
        if res.get("success") and res.get("model") and not res["model"].get("diverged"):
            m = dict(res["model"])
            m["worker_ip"] = k_ip
            m["spec_score"] = scores.get(k_ip.split("_recovered_")[0], 1.0)
            valid_models.append(m)

    if not valid_models:
        if not quiet:
            print("\nError: No valid worker models returned to form the Council.")
        return {"success": False, "cluster_wall_s": round(cluster_wall_s, 4)}

    council_members = compute_council_weights(
        valid_models, total_rows, model_type=model_type, agg_mode=agg_mode, min_weight=min_weight
    )
    consensus_dict = aggregate_member_models(council_members, model_type=model_type)
    consensus_params = _model_dict_to_params(consensus_dict, model_type=model_type)

    # Evaluate final Council ONCE on held-out test set
    council_test = evaluate_params(test_x, test_y, consensus_params, model_type=model_type) if test_y else None
    val_x, val_y = load_data(effective_val) if os.path.exists(effective_val) else ([], [])
    council_val = evaluate_params(val_x, val_y, consensus_params, model_type=model_type) if val_y else None

    if not quiet and council_test:
        print("-" * 66)
        print(f"Cluster Wall Time : {cluster_wall_s:.4f}s | Active Models: {len(council_members)}")
        print(f"Held-Out Test     : Loss={council_test['loss']:.4f} | R2/Acc={council_test['r2_score']:.4f}")

    if save_artifacts:
        models_dir = os.path.join(scriptdir, "Trained_Models")
        os.makedirs(models_dir, exist_ok=True)
        payload = {
            "mode": "one_shot_council",
            "model_type": model_type,
            "strategy": strategy,
            "agg_mode": agg_mode,
            "council_size": len(council_members),
            "learning_rate": l_rate,
            "cluster_wall_s": round(cluster_wall_s, 4),
            "consensus_weights": consensus_dict,
            "test_metrics": {k: round(float(v), 6) for k, v in council_test.items() if k != "samples"} if council_test else {},
            "members": council_members,
        }
        with open(os.path.join(models_dir, "council_weights.json"), "w", encoding="utf-8") as cjf:
            json.dump(payload, cjf, indent=4)
        generate_council_script(
            os.path.join(models_dir, "council_model.py"),
            council_members,
            consensus_dict,
            council_test or {},
            council_test["samples"] if council_test else [],
            model_type=model_type,
        )

    return {
        "success": True,
        "cluster_wall_s": round(cluster_wall_s, 4),
        "alloc": alloc,
        "scores": scores,
        "caps": caps,
        "worker_results": {k: {kk: vv for kk, vv in v.items() if kk != "log"} for k, v in results.items()},
        "consensus": consensus_dict,
        "val_metrics": {k: v for k, v in council_val.items() if k != "samples"} if council_val else {},
        "test_metrics": {k: v for k, v in council_test.items() if k != "samples"} if council_test else {},
        "recovery_events": recovery_events if enable_recovery else [],
    }


# ==============================================================================
# MODE 3: ITERATIVE FEDERATED AVERAGING (FedAvg) SYNCHRONOUS TRAINING
# ==============================================================================

def iterative_fedavg(wkr_ips, scriptpath, datapath, upload_fn, format_bytes_fn, wkr_specs=None,
                     l_rate=0.05, val_path=None, test_path=None, rounds=10, local_epochs=5,
                     model_type="linear", strategy="calibrated", non_iid=False, seed=42,
                     ram_caps=None, enable_recovery=True, proxy_fn=None, auth_secret=None,
                     hmac_fn=None, timeout=60.0, save_artifacts=True, quiet=False):
    """
    Mode 3 - Iterative Synchronous FedAvg Training:
    Executes `rounds` BSP-style synchronous communication rounds:
      1. Broadcasts global parameters theta^(r) to all workers.
      2. Each worker runs `local_epochs` gradient updates on its allocated shard.
      3. Master aggregates theta^(r+1) = sum_i (N_i / N_total) * theta_i^(r)
         and tracks round-by-round validation performance.
      4. Evaluates final converged global model once on held-out test set.
    """
    worker_list = list(wkr_ips)
    num_workers = len(worker_list)
    wkr_specs = wkr_specs or {}

    with open(datapath, "r", encoding="utf-8") as f:
        valid_lines = [l.strip() for l in f if l.strip() and not l.strip().startswith("#")]

    scriptdir = os.path.dirname(os.path.abspath(scriptpath))
    temp_dir = os.path.join(scriptdir, "Temp_Jobs")
    os.makedirs(temp_dir, exist_ok=True)
    temp_files = []

    if val_path and os.path.exists(val_path):
        train_lines = list(valid_lines)
        effective_val = val_path
        test_cand = test_path or os.path.join(scriptdir, "ai_test_data.txt")
        test_x, test_y = load_data(test_cand) if os.path.exists(test_cand) else ([], [])
    else:
        rng = random.Random(seed)
        shuffled = list(valid_lines)
        rng.shuffle(shuffled)
        test_cand = test_path or os.path.join(scriptdir, "ai_test_data.txt")
        if os.path.exists(test_cand) and os.path.abspath(datapath) != os.path.abspath(test_cand):
            v_idx = max(num_workers, int(len(shuffled) * 0.75))
            train_lines = shuffled[:v_idx]
            val_lines = shuffled[v_idx:]
            test_x, test_y = load_data(test_cand)
        else:
            t_end = max(num_workers, int(len(shuffled) * 0.6))
            v_end = max(t_end + 1, int(len(shuffled) * 0.8))
            train_lines = shuffled[:t_end]
            val_lines = shuffled[t_end:v_end]
            test_x, test_y = _lines_to_arrays(shuffled[v_end:])

        effective_val = os.path.join(temp_dir, f"_fed_val_{uuid.uuid4().hex[:6]}.txt")
        with open(effective_val, "w", encoding="utf-8") as vf:
            vf.write("\n".join(val_lines) + "\n")
        temp_files.append(effective_val)

    val_x, val_y = load_data(effective_val)

    if non_iid:
        train_lines = sorted(train_lines, key=lambda ln: (float(ln.split(",")[-1]), float(ln.split(",")[0])))
    else:
        rng = random.Random(seed)
        rng.shuffle(train_lines)

    sample_x, _ = _lines_to_arrays(train_lines[:1])
    n_features = len(sample_x[0])
    total_rows = len(train_lines)
    alloc, scores, caps = allocate_shards(
        total_rows, worker_list, wkr_specs=wkr_specs, strategy=strategy, ram_caps=ram_caps
    )

    shard_paths = {}
    idx_ptr = 0
    for idx, ip in enumerate(worker_list):
        cnt = alloc[ip]
        subset = train_lines[idx_ptr:idx_ptr + cnt]
        idx_ptr += cnt
        part_path = os.path.join(temp_dir, f"_fed_part_{idx + 1}_{uuid.uuid4().hex[:6]}.txt")
        with open(part_path, "w", encoding="utf-8") as pf:
            pf.write("\n".join(subset) + "\n")
        temp_files.append(part_path)
        shard_paths[ip] = part_path

    # Global model initialization
    global_params = init_model_params(n_features, model_type=model_type, hidden_dim=32, seed=seed)
    global_dict = serialize_params(global_params, model_type=model_type)
    round_history = []
    active_workers = list(worker_list)
    t_total0 = time.perf_counter()

    if not quiet:
        print("\n" + "=" * 66)
        print(f"   MODE 3: ITERATIVE FEDAVG ({rounds} ROUNDS x {local_epochs} LOCAL EPOCHS)")
        print("=" * 66)

    try:
        for r in range(1, rounds + 1):
            w_file = os.path.join(temp_dir, f"_global_r{r}_{uuid.uuid4().hex[:6]}.json")
            with open(w_file, "w", encoding="utf-8") as wf:
                json.dump(global_dict, wf)
            temp_files.append(w_file)

            round_results = {}
            lock = thread.Lock()
            threads = []
            for ip in active_workers:
                t = thread.Thread(
                    target=_dispatch_ai_worker,
                    args=(ip, scriptpath, shard_paths[ip], effective_val, l_rate,
                          f"FedAvg R{r}/{rounds}", upload_fn, format_bytes_fn, round_results, lock),
                    kwargs={
                        "epochs": local_epochs, "model_type": model_type,
                        "init_weights_path": w_file, "seed": seed + r,
                        "proxy_fn": proxy_fn, "auth_secret": auth_secret, "hmac_fn": hmac_fn,
                        "timeout": timeout, "quiet": True,
                    },
                )
                threads.append(t)
                t.start()
            for t in threads:
                t.join()

            # Fault recovery for dropped workers
            if enable_recovery:
                failed = [ip for ip in active_workers if not round_results.get(ip, {}).get("success")]
                for f_ip in failed:
                    backup_ip = _select_healthy_fallback(f_ip, active_workers, wkr_specs, proxy_fn=proxy_fn)
                    if backup_ip is not None:
                        rec = {}
                        _dispatch_ai_worker(
                            backup_ip, scriptpath, shard_paths[f_ip], effective_val, l_rate,
                            f"FedAvg R{r} Rec", upload_fn, format_bytes_fn, rec, thread.Lock(),
                            epochs=local_epochs, model_type=model_type,
                            init_weights_path=w_file, seed=seed + r,
                            proxy_fn=proxy_fn, auth_secret=auth_secret, hmac_fn=hmac_fn,
                            timeout=timeout, quiet=True,
                        )
                        if rec.get(backup_ip, {}).get("success"):
                            round_results[f"{backup_ip}_rec_{f_ip}"] = rec[backup_ip]

            valid_round = []
            for k_ip, res in round_results.items():
                if res.get("success") and res.get("model") and not res["model"].get("diverged"):
                    m = dict(res["model"])
                    m["worker_ip"] = k_ip
                    m["weight"] = float(m.get("train_samples", 1))
                    valid_round.append(m)

            if not valid_round:
                break

            global_dict = aggregate_member_models(valid_round, model_type=model_type)
            global_params = _model_dict_to_params(global_dict, model_type=model_type)
            val_eval = evaluate_params(val_x, val_y, global_params, model_type=model_type)
            round_history.append({
                "round": r,
                "val_loss": round(val_eval["loss"], 6),
                "val_r2": round(val_eval["r2_score"], 6),
                "val_acc": round(val_eval["accuracy"], 6),
                "elapsed_s": round(time.perf_counter() - t_total0, 4),
            })
            if not quiet:
                print(f"  Round {r:2d}/{rounds} | Val Loss: {val_eval['loss']:.4f} | Val R2/Acc: {val_eval['r2_score']:.4f}")
    finally:
        for fp in temp_files:
            if os.path.exists(fp):
                try:
                    os.remove(fp)
                except OSError:
                    pass

    total_wall_s = time.perf_counter() - t_total0
    test_eval = evaluate_params(test_x, test_y, global_params, model_type=model_type) if test_y else None

    if save_artifacts:
        models_dir = os.path.join(scriptdir, "Trained_Models")
        os.makedirs(models_dir, exist_ok=True)
        payload = dict(global_dict)
        payload.update({
            "mode": "iterative_fedavg",
            "model_type": model_type,
            "learning_rate": l_rate,
            "rounds": rounds,
            "local_epochs": local_epochs,
            "cluster_wall_s": round(total_wall_s, 4),
            "test_metrics": {k: round(float(v), 6) for k, v in test_eval.items() if k != "samples"} if test_eval else {},
            "round_history": round_history,
        })
        with open(os.path.join(models_dir, "fedavg_weights.json"), "w", encoding="utf-8") as fj:
            json.dump(payload, fj, indent=4)
        generate_standalone_model_script(
            os.path.join(models_dir, "fedavg_model.py"),
            payload,
            test_eval["samples"] if test_eval else [],
        )

    return {
        "success": len(round_history) > 0,
        "cluster_wall_s": round(total_wall_s, 4),
        "global_weights": global_dict,
        "round_history": round_history,
        "test_metrics": {k: v for k, v in test_eval.items() if k != "samples"} if test_eval else {},
    }


# ==============================================================================
# MAIN ENTRY POINT CALLED BY GRIDAPP.PY
# ==============================================================================

def start_ai_training(wkr_ips, ai_script_path, ai_data_path, upload_fn, format_bytes_fn,
                      wkr_specs=None, proxy_fn=None, auth_secret=None, hmac_fn=None):
    """Entry point invoked by GridApp.py when the user selects AI Training."""
    if not wkr_ips:
        print("Error: No worker IPs added. Please add at least one worker IP first.")
        return

    scriptdir = os.path.dirname(os.path.abspath(__file__))
    scriptpath = ai_script_path if os.path.isabs(ai_script_path) else os.path.join(scriptdir, ai_script_path)
    datapath = ai_data_path if os.path.isabs(ai_data_path) else os.path.join(scriptdir, ai_data_path)

    if not os.path.exists(scriptpath):
        print(f"Error: AI Script file '{scriptpath}' not found.")
        return
    if not os.path.exists(datapath):
        print(f"Error: AI Dataset file '{datapath}' not found.")
        return

    print("\n--- Distributed AI Training Modes ---")
    print(f"Script : {os.path.basename(scriptpath)} | Dataset: {os.path.basename(datapath)} | Workers: {len(wkr_ips)}")
    print("(M)ultiple Testing : Parallel learning-rate sweep with validation selection")
    print("(D)ata Splitting   : One-shot spec-proportional training + Validation-Weighted Council")
    print("(F)edAvg           : Iterative synchronous Federated Averaging across global rounds")
    mode = input("Select AI training mode (M/D/F): ").strip().upper()

    if mode == "M":
        multiple_testing(wkr_ips, scriptpath, datapath, upload_fn, format_bytes_fn,
                         proxy_fn=proxy_fn, auth_secret=auth_secret, hmac_fn=hmac_fn)
    elif mode == "D":
        data_splitting(wkr_ips, scriptpath, datapath, upload_fn, format_bytes_fn,
                       wkr_specs=wkr_specs, proxy_fn=proxy_fn, auth_secret=auth_secret, hmac_fn=hmac_fn)
    elif mode == "F":
        iterative_fedavg(wkr_ips, scriptpath, datapath, upload_fn, format_bytes_fn,
                         wkr_specs=wkr_specs, proxy_fn=proxy_fn, auth_secret=auth_secret, hmac_fn=hmac_fn)
    else:
        print("Invalid AI mode selection.")
