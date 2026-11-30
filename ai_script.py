import os

# Keep BLAS single-threaded inside explicit Python worker threads to avoid oversubscription
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import sys
import json
import math
import time
import ctypes
import random
from concurrent.futures import ThreadPoolExecutor

try:
    import numpy as np
    _HAS_NUMPY = True
except ImportError:
    np = None
    _HAS_NUMPY = False

# ==============================================================================
# DEFAULT CONFIGURATION
# These values are used when run directly or overridden by AITrainer.py.
# ==============================================================================
DEFAULT_DATA_FILE = "ai_data.txt"
DEFAULT_VAL_FILE = ""
DEFAULT_TEST_FILE = "ai_test_data.txt"
DEFAULT_LEARNING_RATE = 0.01
DEFAULT_EPOCHS = 200
MODEL_TYPE = "linear"          # "linear", "logistic", or "mlp"
MLP_HIDDEN_DIM = 32
SEED = 42
INIT_WEIGHTS_JSON = ""         # Optional JSON string or filename for Iterative FedAvg
SAVE_LOCAL_ARTIFACTS = True


def _get_effective_cores():
    """Returns logical cores accessible to this process (respecting OS affinity)."""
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


def load_data(filepath):
    """
    Reads a comma-separated dataset file (x_1, ..., x_d, y) and returns:
    - x_data: list of feature vectors
    - y_data: list of target floats
    """
    x_data = []
    y_data = []
    if not filepath or not os.path.exists(filepath):
        return x_data, y_data

    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = [float(val) for val in line.split(",")]
            if len(parts) >= 2:
                x_data.append(parts[:-1])
                y_data.append(parts[-1])
    return x_data, y_data


def _sigmoid_np(z):
    z_clip = np.clip(z, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-z_clip))


def init_model_params(n_features, model_type="linear", hidden_dim=32, seed=42, init_weights=None):
    """Initializes model weights (from `init_weights` if provided, else deterministic init)."""
    if init_weights is not None:
        if model_type in ("linear", "logistic"):
            return {
                "w": np.array(init_weights["weights"], dtype=np.float64),
                "bias": float(init_weights["bias"]),
            }
        else:
            return {
                "W1": np.array(init_weights["W1"], dtype=np.float64),
                "b1": np.array(init_weights["b1"], dtype=np.float64),
                "W2": np.array(init_weights["W2"], dtype=np.float64),
                "b2": float(init_weights["b2"]),
            }

    if model_type in ("linear", "logistic"):
        return {
            "w": np.zeros(n_features, dtype=np.float64),
            "bias": 0.0,
        }
    rng = np.random.default_rng(seed)
    scale1 = math.sqrt(2.0 / max(1, n_features))
    scale2 = math.sqrt(1.0 / max(1, hidden_dim))
    return {
        "W1": rng.standard_normal((n_features, hidden_dim), dtype=np.float64) * scale1,
        "b1": np.zeros(hidden_dim, dtype=np.float64),
        "W2": rng.standard_normal((hidden_dim, 1), dtype=np.float64) * scale2,
        "b2": 0.0,
    }


def predict_array(X, params, model_type="linear"):
    """Computes model predictions for feature matrix X (shape N x d)."""
    X_np = np.asarray(X, dtype=np.float64)
    if model_type == "linear":
        return X_np @ params["w"] + params["bias"]
    elif model_type == "logistic":
        return _sigmoid_np(X_np @ params["w"] + params["bias"])
    elif model_type == "mlp":
        h = np.maximum(0.0, X_np @ params["W1"] + params["b1"])
        logits = (h @ params["W2"]).ravel() + params["b2"]
        return _sigmoid_np(logits)
    raise ValueError(f"Unsupported model_type: {model_type}")


def evaluate_params(x_eval, y_eval, params, model_type="linear"):
    """
    Evaluates a regression or binary classification model on a split (validation or test).
    Returns loss/MSE, MAE (regression), R^2 (regression), accuracy & F1 (classification),
    plus up to 5 sample rows for reporting.
    """
    n = len(y_eval)
    if n == 0:
        return {"loss": 0.0, "mse": 0.0, "mae": 0.0, "r2_score": 0.0, "accuracy": 0.0, "f1": 0.0, "samples": []}

    X_np = np.asarray(x_eval, dtype=np.float64)
    y_np = np.asarray(y_eval, dtype=np.float64)
    preds = predict_array(X_np, params, model_type=model_type)

    samples = []
    for i in range(min(5, n)):
        row = {"features": [round(float(v), 3) for v in X_np[i]], "actual": round(float(y_np[i]), 3), "predicted": round(float(preds[i]), 4)}
        if X_np.shape[1] >= 2:
            row["x1"] = round(float(X_np[i, 0]), 2)
            row["x2"] = round(float(X_np[i, 1]), 2)
            row["error"] = round(abs(float(preds[i]) - float(y_np[i])), 3)
        samples.append(row)

    if model_type == "linear":
        err = preds - y_np
        mse = float(np.mean(err ** 2))
        mae = float(np.mean(np.abs(err)))
        ss_res = float(np.sum(err ** 2))
        ss_tot = float(np.sum((y_np - np.mean(y_np)) ** 2))
        r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else 0.0
        return {"loss": mse, "mse": mse, "mae": mae, "r2_score": r2, "accuracy": 0.0, "f1": 0.0, "samples": samples}

    # Binary classification (logistic / mlp)
    eps = 1e-12
    p_clip = np.clip(preds, eps, 1.0 - eps)
    bce = float(-np.mean(y_np * np.log(p_clip) + (1.0 - y_np) * np.log(1.0 - p_clip)))
    y_hat = (preds >= 0.5).astype(np.float64)
    acc = float(np.mean(y_hat == y_np))
    tp = float(np.sum((y_hat == 1.0) & (y_np == 1.0)))
    fp = float(np.sum((y_hat == 1.0) & (y_np == 0.0)))
    fn = float(np.sum((y_hat == 0.0) & (y_np == 1.0)))
    f1 = (2.0 * tp) / (2.0 * tp + fp + fn) if (2.0 * tp + fp + fn) > 0 else 0.0
    return {"loss": bce, "mse": bce, "mae": 1.0 - acc, "r2_score": acc, "accuracy": acc, "f1": f1, "samples": samples}


def evaluate_model(x_test, y_test, w1, w2, bias):
    """Backwards-compatible wrapper for 2-feature linear regression evaluation."""
    params = {"w": np.array([w1, w2], dtype=np.float64), "bias": float(bias)}
    return evaluate_params(x_test, y_test, params, model_type="linear")


def train_model_array(X_train, y_train, learning_rate=0.01, epochs=200, model_type="linear",
                      hidden_dim=32, seed=42, init_weights=None, cores=None, record_history=False):
    """
    Trains linear, logistic, or 2-layer MLP models using exact Batch Gradient Descent
    parallelized across `cores` GIL-releasing NumPy worker threads.
    Returns (params_dict, train_loss, diverged, history, elapsed_s).
    """
    X_np = np.asarray(X_train, dtype=np.float64)
    y_np = np.asarray(y_train, dtype=np.float64)
    n_train, n_features = X_np.shape
    if cores is None:
        cores = _get_effective_cores()
    use_threads = min(cores, n_train) if n_train >= 128 and cores > 1 else 1

    params = init_model_params(n_features, model_type=model_type, hidden_dim=hidden_dim, seed=seed, init_weights=init_weights)
    x_chunks = np.array_split(X_np, use_threads) if use_threads > 1 else [X_np]
    y_chunks = np.array_split(y_np, use_threads) if use_threads > 1 else [y_np]

    diverged = False
    train_loss = 0.0
    history = []
    t0 = time.perf_counter()

    def _grad_linear(pair):
        xc, yc = pair
        err = (xc @ params["w"] + params["bias"]) - yc
        loss_sum = float(np.dot(err, err))
        dw_sum = 2.0 * (xc.T @ err)
        db_sum = 2.0 * float(np.sum(err))
        return loss_sum, dw_sum, db_sum

    def _grad_logistic(pair):
        xc, yc = pair
        preds = _sigmoid_np(xc @ params["w"] + params["bias"])
        p_clip = np.clip(preds, 1e-12, 1.0 - 1e-12)
        loss_sum = float(-np.sum(yc * np.log(p_clip) + (1.0 - yc) * np.log(1.0 - p_clip)))
        err = preds - yc
        dw_sum = xc.T @ err
        db_sum = float(np.sum(err))
        return loss_sum, dw_sum, db_sum

    def _grad_mlp(pair):
        xc, yc = pair
        z1 = xc @ params["W1"] + params["b1"]
        h = np.maximum(0.0, z1)
        logits = (h @ params["W2"]).ravel() + params["b2"]
        preds = _sigmoid_np(logits)
        p_clip = np.clip(preds, 1e-12, 1.0 - 1e-12)
        loss_sum = float(-np.sum(yc * np.log(p_clip) + (1.0 - yc) * np.log(1.0 - p_clip)))
        dz2 = (preds - yc).reshape(-1, 1)
        dW2 = h.T @ dz2
        db2 = float(np.sum(dz2))
        dh = dz2 @ params["W2"].T
        dh[z1 <= 0.0] = 0.0
        dW1 = xc.T @ dh
        db1 = np.sum(dh, axis=0)
        return loss_sum, dW1, db1, dW2, db2

    grad_fn = {"linear": _grad_linear, "logistic": _grad_logistic, "mlp": _grad_mlp}[model_type]

    ex = ThreadPoolExecutor(max_workers=use_threads) if use_threads > 1 else None
    try:
        pairs = list(zip(x_chunks, y_chunks))
        for epoch in range(1, epochs + 1):
            if ex is not None:
                parts = list(ex.map(grad_fn, pairs))
            else:
                parts = [grad_fn(pairs[0])]

            total_loss = sum(p[0] for p in parts)
            train_loss = total_loss / n_train

            if math.isnan(train_loss) or math.isinf(train_loss) or train_loss > 1e12:
                diverged = True
                if record_history:
                    history.append(None)
                break

            if model_type in ("linear", "logistic"):
                dw = sum(p[1] for p in parts) / n_train
                db = sum(p[2] for p in parts) / n_train
                params["w"] -= learning_rate * dw
                params["bias"] -= learning_rate * db
            else:
                dW1 = sum(p[1] for p in parts) / n_train
                db1 = sum(p[2] for p in parts) / n_train
                dW2 = sum(p[3] for p in parts) / n_train
                db2 = sum(p[4] for p in parts) / n_train
                params["W1"] -= learning_rate * dW1
                params["b1"] -= learning_rate * db1
                params["W2"] -= learning_rate * dW2
                params["b2"] -= learning_rate * db2

            if record_history:
                history.append(round(train_loss, 6))
    finally:
        if ex is not None:
            ex.shutdown(wait=True)

    elapsed_s = time.perf_counter() - t0
    return params, train_loss, diverged, history, elapsed_s


def serialize_params(params, model_type="linear"):
    """Converts NumPy parameter dictionary into JSON-serializable lists/floats."""
    if model_type in ("linear", "logistic"):
        w_list = [round(float(v), 8) for v in params["w"]]
        out = {"weights": w_list, "bias": round(float(params["bias"]), 8)}
        if len(w_list) >= 2:
            out["w1"] = w_list[0]
            out["w2"] = w_list[1]
        return out
    return {
        "W1": [[round(float(x), 8) for x in row] for row in params["W1"]],
        "b1": [round(float(x), 8) for x in params["b1"]],
        "W2": [[round(float(x), 8) for x in row] for row in params["W2"]],
        "b2": round(float(params["b2"]), 8),
    }


def generate_standalone_model_script(output_path, weights_info, test_samples):
    """
    Generates a standalone, working Python inference script with learned weights
    baked directly into the code (supporting linear, logistic, and MLP models).
    """
    model_type = weights_info.get("model_type", "linear")
    lr = weights_info.get("learning_rate", 0.01)

    if model_type in ("linear", "logistic"):
        w_list = weights_info.get("weights") or [weights_info.get("w1", 0.0), weights_info.get("w2", 0.0)]
        bias = weights_info.get("bias", 0.0)
        body = f'''WEIGHTS = {repr(w_list)}
BIAS = {float(bias):.8f}
MODEL_TYPE = {repr(model_type)}


def predict(*features):
    z = sum(w * float(x) for w, x in zip(WEIGHTS, features)) + BIAS
    if MODEL_TYPE == "logistic":
        z = max(-60.0, min(60.0, z))
        return 1.0 / (1.0 + math.exp(-z))
    return z
'''
    else:
        body = f'''W1 = {repr(weights_info["W1"])}
B1 = {repr(weights_info["b1"])}
W2 = {repr(weights_info["W2"])}
B2 = {float(weights_info["b2"]):.8f}
MODEL_TYPE = "mlp"


def predict(*features):
    x = [float(v) for v in features]
    h = []
    for j in range(len(B1)):
        z = sum(x[i] * W1[i][j] for i in range(len(x))) + B1[j]
        h.append(z if z > 0.0 else 0.0)
    logit = sum(h[j] * W2[j][0] for j in range(len(h))) + B2
    logit = max(-60.0, min(60.0, logit))
    return 1.0 / (1.0 + math.exp(-logit))
'''

    sample_tuples = []
    for s in test_samples:
        feats = s.get("features") or [s.get("x1", 0.0), s.get("x2", 0.0)]
        sample_tuples.append((feats, s.get("actual", 0.0)))

    script_content = f'''"""
Standalone Trained AI Model Script ({model_type})
Automatically generated after training (lr={lr}).
"""
import sys
import math

{body}
TEST_SAMPLES = {repr(sample_tuples)}


def run_self_test():
    print("=" * 60)
    print(f"    TRAINED AI MODEL ({{MODEL_TYPE.upper()}}) - STANDALONE EXECUTION")
    print("=" * 60)
    print(f"Training LR : {lr}\\n")
    for feats, actual in TEST_SAMPLES:
        pred = predict(*feats)
        print(f"Input {{feats}} -> Predicted: {{pred:.4f}} | Actual: {{actual:.4f}}")
    if len(sys.argv) > 1:
        custom = [float(a) for a in sys.argv[1:]]
        print(f"\\nCustom Prediction for {{custom}}: {{predict(*custom):.4f}}")


if __name__ == "__main__":
    run_self_test()
'''
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(script_content)


def _load_init_weights(scriptdir):
    if not INIT_WEIGHTS_JSON:
        return None
    if isinstance(INIT_WEIGHTS_JSON, dict):
        return INIT_WEIGHTS_JSON
    s = str(INIT_WEIGHTS_JSON).strip()
    if s.startswith("{"):
        return json.loads(s)
    cand = s if os.path.isabs(s) else os.path.join(scriptdir, s)
    if os.path.exists(cand):
        with open(cand, "r", encoding="utf-8") as f:
            return json.load(f)
    return None


def train():
    """
    Main training and validation/evaluation routine:
    - When invoked by AITrainer with a dedicated validation file (`DEFAULT_VAL_FILE`),
      workers train on `datapath` and evaluate ONLY on `DEFAULT_VAL_FILE` (zero test leakage).
    - When invoked standalone without `DEFAULT_VAL_FILE`, splits data 60/20/20
      (Train / Validation / Test) with deterministic shuffling (`SEED`).
    """
    scriptdir = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else "."
    default_data = os.path.join(scriptdir, DEFAULT_DATA_FILE)
    datapath = sys.argv[1] if len(sys.argv) > 1 else default_data
    try:
        learning_rate = float(sys.argv[2]) if len(sys.argv) > 2 else float(DEFAULT_LEARNING_RATE)
    except ValueError:
        learning_rate = float(DEFAULT_LEARNING_RATE)
    epochs = int(sys.argv[3]) if len(sys.argv) > 3 else int(DEFAULT_EPOCHS)

    all_x, all_y = load_data(datapath)
    if len(all_y) == 0:
        print("Error: Dataset is empty or could not be loaded.")
        return

    val_path = ""
    if DEFAULT_VAL_FILE:
        val_path = DEFAULT_VAL_FILE if os.path.isabs(DEFAULT_VAL_FILE) else os.path.join(scriptdir, DEFAULT_VAL_FILE)
    val_x, val_y = load_data(val_path) if val_path else ([], [])

    test_x, test_y = [], []
    if len(val_y) > 0:
        # Distributed worker mode: evaluate strictly on validation set; never touch test set
        train_x, train_y = all_x, all_y
    else:
        # Standalone execution: check dedicated test file or create 60/20/20 Train/Val/Test split
        default_test = ""
        if DEFAULT_TEST_FILE:
            cand = DEFAULT_TEST_FILE if os.path.isabs(DEFAULT_TEST_FILE) else os.path.join(scriptdir, DEFAULT_TEST_FILE)
            if not os.path.exists(cand):
                parent_cand = os.path.join(os.path.dirname(scriptdir), DEFAULT_TEST_FILE)
                if os.path.exists(parent_cand):
                    cand = parent_cand
            if os.path.exists(cand) and os.path.abspath(cand) != os.path.abspath(datapath):
                default_test = cand

        paired = list(zip(all_x, all_y))
        rng = random.Random(SEED)
        rng.shuffle(paired)
        shuf_x = [p[0] for p in paired]
        shuf_y = [p[1] for p in paired]

        if default_test:
            # 75% Train / 25% Val from datapath; held-out Test from default_test
            v_split = max(1, int(len(shuf_y) * 0.75))
            train_x, train_y = shuf_x[:v_split], shuf_y[:v_split]
            val_x, val_y = shuf_x[v_split:], shuf_y[v_split:]
            test_x, test_y = load_data(default_test)
        else:
            n_tot = len(shuf_y)
            t_end = max(1, int(n_tot * 0.6))
            v_end = max(t_end + 1, int(n_tot * 0.8))
            train_x, train_y = shuf_x[:t_end], shuf_y[:t_end]
            val_x, val_y = shuf_x[t_end:v_end], shuf_y[t_end:v_end]
            test_x, test_y = shuf_x[v_end:], shuf_y[v_end:]

    init_w = _load_init_weights(scriptdir)
    cores = _get_effective_cores()

    print("=== AI Model Training & Validation ===")
    print(f"Model Type    : {MODEL_TYPE} | Cores: {cores}")
    print(f"Dataset Path  : {os.path.basename(datapath)}")
    print(f"Learning Rate : {learning_rate} | Epochs: {epochs}")
    print(f"Train Samples : {len(train_y)} | Val Samples: {len(val_y)}")

    params, train_loss, diverged, _, elapsed_s = train_model_array(
        train_x, train_y,
        learning_rate=learning_rate,
        epochs=epochs,
        model_type=MODEL_TYPE,
        hidden_dim=MLP_HIDDEN_DIM,
        seed=SEED,
        init_weights=init_w,
        cores=cores,
    )

    val_metrics = evaluate_params(val_x, val_y, params, model_type=MODEL_TYPE) if len(val_y) > 0 else {
        "loss": train_loss, "mse": train_loss, "mae": 0.0, "r2_score": 0.0, "accuracy": 0.0, "f1": 0.0, "samples": []
    }

    safe_val_loss = round(val_metrics["loss"], 6) if not (diverged or math.isnan(val_metrics["loss"]) or math.isinf(val_metrics["loss"])) else 999999.0
    safe_val_mse = round(val_metrics["mse"], 6) if not (diverged or math.isnan(val_metrics["mse"]) or math.isinf(val_metrics["mse"])) else 999999.0
    safe_val_mae = round(val_metrics["mae"], 6) if not (diverged or math.isnan(val_metrics["mae"]) or math.isinf(val_metrics["mae"])) else 999999.0
    safe_val_r2 = round(val_metrics["r2_score"], 6) if not (diverged or math.isnan(val_metrics["r2_score"]) or math.isinf(val_metrics["r2_score"])) else 0.0

    result_payload = {
        "model_type": MODEL_TYPE,
        "n_features": len(train_x[0]),
        "learning_rate": learning_rate,
        "epochs": epochs,
        "cores_used": cores,
        "train_samples": len(train_y),
        "val_samples": len(val_y),
        "train_loss": round(train_loss, 6) if not (diverged or math.isnan(train_loss) or math.isinf(train_loss)) else 999999.0,
        "val_loss": safe_val_loss,
        "val_mse": safe_val_mse,
        "val_mae": safe_val_mae,
        "val_r2": safe_val_r2,
        "val_acc": round(val_metrics["accuracy"], 6) if not diverged else 0.0,
        "val_f1": round(val_metrics["f1"], 6) if not diverged else 0.0,
        "train_time_s": round(elapsed_s, 4),
        "diverged": diverged,
    }
    if not diverged:
        result_payload.update(serialize_params(params, model_type=MODEL_TYPE))
    else:
        if MODEL_TYPE in ("linear", "logistic"):
            result_payload["weights"] = [0.0] * len(train_x[0])
            result_payload["bias"] = 0.0
            result_payload["w1"] = 0.0
            result_payload["w2"] = 0.0

    print(f"Train Time    : {elapsed_s:.4f}s | Val Loss: {safe_val_loss:.4f} | Val Score: {safe_val_r2:.4f}")

    if len(test_y) > 0:
        test_metrics = evaluate_params(test_x, test_y, params, model_type=MODEL_TYPE)
        result_payload["test_samples"] = len(test_y)
        result_payload["test_mse"] = round(test_metrics["mse"], 6)
        result_payload["test_mae"] = round(test_metrics["mae"], 6)
        result_payload["test_r2"] = round(test_metrics["r2_score"], 6)
        result_payload["test_acc"] = round(test_metrics["accuracy"], 6)
        print(f"Held-Out Test : Loss={test_metrics['loss']:.4f} | R2/Acc={test_metrics['r2_score']:.4f}")

    # Clean up temporary uploaded slices on worker nodes after training
    for tmp_f, prefixes in ((datapath, ("temp_data_", "_partition_")),
                            (val_path, ("temp_val_",)),
                            (str(INIT_WEIGHTS_JSON) if INIT_WEIGHTS_JSON else "", ("temp_weights_",))):
        if tmp_f and os.path.basename(tmp_f).startswith(prefixes):
            full_tmp = tmp_f if os.path.isabs(tmp_f) else os.path.join(scriptdir, tmp_f)
            if os.path.exists(full_tmp):
                try:
                    os.remove(full_tmp)
                except OSError:
                    pass

    if SAVE_LOCAL_ARTIFACTS and not diverged:
        try:
            models_dir = os.path.join(scriptdir, "Trained_Models")
            os.makedirs(models_dir, exist_ok=True)
            weights_file = os.path.join(models_dir, "trained_weights.json")
            with open(weights_file, "w", encoding="utf-8") as wf:
                json.dump(result_payload, wf, indent=4)
            model_script = os.path.join(models_dir, "trained_model.py")
            samples_for_script = test_metrics["samples"] if len(test_y) > 0 else val_metrics["samples"]
            generate_standalone_model_script(model_script, result_payload, samples_for_script)
            print(f"[Saved] JSON Weights     : Trained_Models/{os.path.basename(weights_file)}")
            print(f"[Saved] Runnable Script  : Trained_Models/{os.path.basename(model_script)}")
        except Exception as e:
            print(f"Warning: Could not save local model files: {e}")

    print(f"\nMODEL_RESULT_JSON:{json.dumps(result_payload)}")


if __name__ == "__main__":
    train()
