"""
Deterministic dataset generators and IID / Non-IID partitioners for
GridApp distributed ML evaluation.
"""
import os
import numpy as np


def make_linear_dataset(n_total=10000, n_features=10, noise_std=0.5, seed=42):
    rng = np.random.default_rng(seed)
    X = rng.uniform(-3.0, 3.0, size=(n_total, n_features))
    w_true = np.linspace(2.5, -1.8, n_features)
    b_true = 3.0
    eps = rng.normal(0.0, noise_std, size=n_total)
    y = X @ w_true + b_true + eps
    return X, y, {"w_true": w_true.tolist(), "b_true": b_true, "noise_std": noise_std}


def make_logistic_dataset(n_total=10000, n_features=10, noise_std=0.6, seed=42):
    rng = np.random.default_rng(seed)
    X = rng.normal(0.0, 1.0, size=(n_total, n_features))
    w_true = np.array([1.8, -1.5, 1.2, -0.9, 0.7] + [0.4 * ((-1) ** i) for i in range(n_features - 5)])[:n_features]
    b_true = 0.25
    logits = X @ w_true + b_true + rng.normal(0.0, noise_std, size=n_total)
    y = (logits >= 0.0).astype(np.float64)
    return X, y, {"noise_std": noise_std}


def make_nonlinear_mlp_dataset(n_total=10000, n_features=10, noise_std=0.25, seed=42):
    """
    Generates a non-linearly separable binary classification problem combining
    radial shell boundaries and pairwise XOR interactions across 10 features.
    """
    rng = np.random.default_rng(seed)
    X = rng.uniform(-2.0, 2.0, size=(n_total, n_features))
    radial = 0.85 * (X[:, 0] ** 2 + X[:, 1] ** 2 - 2.65)
    xor_term = 1.25 * (X[:, 2] * X[:, 3])
    trig_term = 0.75 * np.sin(X[:, 4] * (np.pi / 2.0))
    lin_tail = 0.35 * (X[:, 5] - X[:, 6]) + 0.20 * (X[:, 7] ** 2 - 1.33)
    score = radial + xor_term + trig_term + lin_tail + rng.normal(0.0, noise_std, size=n_total)
    y = (score >= 0.0).astype(np.float64)
    return X, y, {"noise_std": noise_std}


def split_train_val_test(X, y, train_frac=0.6, val_frac=0.2, seed=42):
    rng = np.random.default_rng(seed)
    idx = np.arange(len(y))
    rng.shuffle(idx)
    n = len(y)
    t_end = int(n * train_frac)
    v_end = int(n * (train_frac + val_frac))
    return (
        (X[idx[:t_end]], y[idx[:t_end]]),
        (X[idx[t_end:v_end]], y[idx[t_end:v_end]]),
        (X[idx[v_end:]], y[idx[v_end:]]),
    )


def partition_data(X_train, y_train, counts, non_iid=False, seed=42):
    """
    Splits (X_train, y_train) into len(counts) disjoint shards:
      - non_iid=False: shuffled IID partitioning
      - non_iid=True : sorted by target y and primary feature x0 (strong label/feature skew)
    """
    n = len(y_train)
    if non_iid:
        order = np.lexsort((X_train[:, 0], y_train))
    else:
        rng = np.random.default_rng(seed)
        order = np.arange(n)
        rng.shuffle(order)

    shards = []
    ptr = 0
    for c in counts:
        sl = order[ptr:ptr + c]
        shards.append((X_train[sl], y_train[sl]))
        ptr += c
    return shards


def write_csv_dataset(filepath, X, y):
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    data = np.column_stack([X, y])
    np.savetxt(filepath, data, delimiter=",", fmt="%.6f")
