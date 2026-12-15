"""Window features of daily SMART series in the style of Li et al. (2025, EAAI 152:110674).

For each drive-day and each of eight SMART attributes, statistics over the last L observed days of
the same drive (edge-padded at the drive's first day): last value, change over the window, mean,
standard deviation, minimum, maximum, least-squares slope and number of increases. Counters enter
as log(1 + value); missing values are carried forward within the drive.
"""
import numpy as np
import pandas as pd

ATTR = [f"smart_{k}_raw" for k in (5, 9, 187, 188, 194, 197, 198, 199)]
L = 14
STATS = ["last", "delta", "mean", "std", "min", "max", "slope", "nup"]
FEATURES = [f"{a}_{s}" for a in ATTR for s in STATS] + ["capacity_tb"]


def prepare(b):
    """b: bucket frame sorted by (code, day). Returns values (n, 8) float32 and row starts."""
    v = b[ATTR].groupby(b["code"].to_numpy()).ffill().fillna(0.0).to_numpy(np.float32)
    v = np.log1p(np.clip(v, 0, None))
    code = b["code"].to_numpy()
    new = np.r_[True, code[1:] != code[:-1]]
    start = np.maximum.accumulate(np.where(new, np.arange(len(code)), 0))
    return v, start


def window_index(rows, start):
    k = np.arange(L - 1, -1, -1)
    return np.maximum(rows[:, None] - k[None, :], start[rows][:, None])


def features(v, start, rows, cap):
    """Feature matrix (len(rows), 65) for the given row positions."""
    W = v[window_index(rows, start)]                      # (m, L, 8)
    k = np.arange(L, dtype=np.float32)
    wk = (k - k.mean()) / ((k - k.mean()) ** 2).sum()
    out = np.empty((rows.size, len(ATTR), len(STATS)), np.float32)
    out[:, :, 0] = W[:, -1]
    out[:, :, 1] = W[:, -1] - W[:, 0]
    out[:, :, 2] = W.mean(axis=1)
    out[:, :, 3] = W.std(axis=1)
    out[:, :, 4] = W.min(axis=1)
    out[:, :, 5] = W.max(axis=1)
    out[:, :, 6] = np.einsum("mla,l->ma", W, wk)
    out[:, :, 7] = (np.diff(W, axis=1) > 0).sum(axis=1)
    X = np.concatenate([out.reshape(rows.size, -1), cap[rows][:, None].astype(np.float32)], axis=1)
    return X


def iter_features(v, start, rows, cap, chunk=500_000):
    for i in range(0, rows.size, chunk):
        r = rows[i:i + chunk]
        yield r, features(v, start, r, cap)


def as_frame(X, model_codes, models):
    df = pd.DataFrame(X, columns=FEATURES)
    df["model"] = pd.Categorical.from_codes(model_codes, categories=models)
    return df
