"""B5: cost-aware 1D-CNN (Ahmed & Green, Neural Comput. Appl. 37:1089-1104, 2025) on Backblaze.

Runs on a Colab GPU on the store of build_store.py (uploaded as /content/bucket_*.parquet and
/content/sets.parquet). Input: the last L = 14 reported days of eight SMART attributes, as
log(1 + value) and as change since the first day of the window (16 channels), plus capacity.
Network: two 1D convolutions (32 and 64 filters, kernel 3) with batch normalisation, global max
pooling and two dense layers. Loss: class-weighted focal loss (gamma = 2), the cost-aware loss of
Ahmed & Green. Training data: 2023 drive-days of failing drives within 30 days of failure
(positives) and a 3% sample of 2023 drive-days of TRAINH drives (negatives). Thresholds: quantile
and Learn-then-Test (delta = 0.1) on the per-drive maximum score of CAL drives over 2023, frozen
for 2024-2025. Output: /content/cnn_alarms.parquet
"""
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.stats import beta as beta_dist

ATTR = [f"smart_{k}_raw" for k in (5, 9, 187, 188, 194, 197, 198, 199)]
L, W, DELTA = 14, 30, 0.1
SPLIT, END = 19723, 20453          # 2024-01-01, 2025-12-31 (days since epoch)
ALPHAS = [0.1, 0.05, 0.02, 0.01, 0.005, 0.002, 0.001]
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(0)
rng = np.random.default_rng(5)


def prepare(b):
    v = b[ATTR].groupby(b["code"].to_numpy()).ffill().fillna(0.0).to_numpy(np.float32)
    v = np.log1p(np.clip(v, 0, None))
    code = b["code"].to_numpy()
    new = np.r_[True, code[1:] != code[:-1]]
    start = np.maximum.accumulate(np.where(new, np.arange(len(code)), 0))
    return v, start


def windows(v, start, rows):
    k = np.arange(L - 1, -1, -1)
    idx = np.maximum(rows[:, None] - k[None, :], start[rows][:, None])
    x = v[idx]                                          # (m, L, 8)
    return np.concatenate([x, x - x[:, :1]], axis=2)    # (m, L, 16)


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv1d(16, 32, 3, padding=1), nn.BatchNorm1d(32), nn.ReLU(),
                                  nn.Conv1d(32, 64, 3, padding=1), nn.BatchNorm1d(64), nn.ReLU())
        self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(65, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, x, cap):
        h = self.conv(x.transpose(1, 2)).amax(dim=2)
        return self.head(torch.cat([h, cap[:, None]], dim=1)).squeeze(1)


def focal(logit, y, a_pos, gamma=2.0):
    p = torch.sigmoid(logit)
    pt = torch.where(y > 0.5, p, 1 - p)
    w = torch.where(y > 0.5, a_pos, 1 - a_pos)
    bce = nn.functional.binary_cross_entropy_with_logits(logit, y, reduction="none")
    return (w * (1 - pt) ** gamma * bce).mean()


def cp_ub(k, n):
    return 1.0 if k >= n else float(beta_dist.ppf(1 - DELTA, k + 1, n - k))


def main():
    t0 = time.time()
    sets = pd.read_parquet("/content/sets.parquet")
    ncode = int(sets["code"].max()) + 1
    fail_day = np.full(ncode, -1, np.int64)
    fail_day[sets["code"]] = sets["fail_day"]
    fl = {c: np.zeros(ncode, bool) for c in ("eval", "trainh", "cal", "fail")}
    for c in fl:
        fl[c][sets["code"]] = sets[c].to_numpy()

    Xs, Cs, ys = [], [], []
    for k in range(8):
        b = pd.read_parquet(f"/content/bucket_{k}.parquet")
        v, start = prepare(b)
        code, d = b["code"].to_numpy(), b["day"].to_numpy()
        fd = fail_day[code]
        pos = fl["fail"][code] & (fd >= 0) & (fd < SPLIT) & (d <= fd) & (d > fd - W)
        neg = fl["trainh"][code] & (d < SPLIT) & (rng.random(len(code)) < 0.03)
        r = np.flatnonzero(pos | neg)
        Xs.append(windows(v, start, r))
        Cs.append(b["capacity_tb"].fillna(0).to_numpy(np.float32)[r])
        ys.append(pos[r].astype(np.float32))
    X, C, y = np.concatenate(Xs), np.concatenate(Cs), np.concatenate(ys)
    mu, sd = X.reshape(-1, 16).mean(0), X.reshape(-1, 16).std(0) + 1e-6
    cmu, csd = C.mean(), C.std() + 1e-6
    print("train windows", len(y), "positives", int(y.sum()), f"{time.time()-t0:.0f}s", flush=True)

    net = Net().to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-5)
    a_pos = torch.tensor(float(1 - y.mean()), device=dev)
    Xt = torch.tensor((X - mu) / sd)
    Ct = torch.tensor((C - cmu) / csd)
    yt = torch.tensor(y)
    for ep in range(8):
        net.train()
        perm = torch.randperm(len(yt))
        tot = 0.0
        for i in range(0, len(perm), 2048):
            j = perm[i:i + 2048]
            loss = focal(net(Xt[j].to(dev), Ct[j].to(dev)), yt[j].to(dev), a_pos)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss) * len(j)
        print("epoch", ep, round(tot / len(yt), 5), flush=True)
    del Xt, Ct, yt, X

    @torch.no_grad()
    def score(v, start, rows, cap):
        net.eval()
        out = np.empty(rows.size, np.float32)
        for i in range(0, rows.size, 500_000):
            r = rows[i:i + 500_000]
            x = torch.tensor((windows(v, start, r) - mu) / sd)
            c = torch.tensor((cap[r] - cmu) / csd)
            for j in range(0, len(r), 65536):
                pr = torch.sigmoid(net(x[j:j + 65536].to(dev), c[j:j + 65536].to(dev))).cpu().numpy()
                out[i + j:i + j + len(pr)] = pr
        return out

    calmax = np.full(ncode, -np.inf)
    parts = []
    for k in range(8):
        b = pd.read_parquet(f"/content/bucket_{k}.parquet")
        v, start = prepare(b)
        code, d = b["code"].to_numpy(), b["day"].to_numpy()
        cap = b["capacity_tb"].fillna(0).to_numpy(np.float32)
        fd = fail_day[code]
        cr = np.flatnonzero(fl["cal"][code] & (d < SPLIT))
        np.maximum.at(calmax, code[cr], score(v, start, cr, cap))
        er = np.flatnonzero(fl["eval"][code] & (d >= SPLIT) & (d <= END) & ((fd < 0) | (d <= fd)))
        parts.append(pd.DataFrame({"code": code[er], "day": d[er], "s": score(v, start, er, cap)}))
        print("scored bucket", k, len(cr), len(er), f"{time.time()-t0:.0f}s", flush=True)
    ev = pd.concat(parts, ignore_index=True)
    m = calmax[np.isfinite(calmax)]
    grid = np.unique(np.quantile(m, np.linspace(0.5, 1.0, 4001)))
    eval_codes = np.flatnonzero(fl["eval"])
    out = pd.DataFrame({"code": eval_codes})
    c, dd, s = ev["code"].to_numpy(), ev["day"].to_numpy(), ev["s"].to_numpy()
    for a in ALPHAS:
        lam = np.inf
        for g in grid[::-1]:
            if cp_ub(int((m >= g).sum()), m.size) <= a:
                lam = g
            else:
                break
        for name, thr in (("cnn_quantile", float(np.quantile(m, 1 - a))), ("cnn_ltt", float(lam))):
            hit = s >= thr
            f = pd.Series(dd[hit]).groupby(c[hit]).min()
            col = np.full(ncode, -1, np.int64)
            col[f.index.to_numpy()] = f.to_numpy()
            out[f"{name}@{a}"] = col[eval_codes]
            h = fail_day[eval_codes] < 0
            print(name, a, "FA", round(float((out[f"{name}@{a}"][h] >= 0).mean()), 4),
                  "flagged failures", round(float((out[f"{name}@{a}"][~h] >= 0).mean()), 4), flush=True)
    out.to_parquet("/content/cnn_alarms.parquet", index=False)
    print("done", f"{time.time()-t0:.0f}s", "CAL drives", m.size)


main()
