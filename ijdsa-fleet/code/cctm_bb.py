"""B1: conditional conformal test martingale (Shaer, Bar, Prinster & Romano, ICML 2026) per drive.

Follows the authors' code (github.com/shaersh/cctm, cond_ctm.py, utils.py, optimization.py): each new
score is mapped through the empirical CDF of a fixed null reference set D0, the bet is
    1 + (eta (u - 1/2) - sqrt(eta^2 + k^2) eps) / (1/2 + (1 + k) eps),
with eps the DKW band of D0 at level ci_delta, and eta is updated by Online Newton Step and clipped
to [-D, D]; |eta| < C is treated as 0 when betting. Defaults of the authors' experiments:
ci_delta = 0.1, D = 0.5, C = 0.1, k = 1e-6, 10 warm-up steps. Because the daily score is zero on
most days, the randomised empirical CDF of the authors' utils (empirical_cdf_rand) is used.
D0 for a drive is the set of 2023 drive-day scores of healthy CAL drives of the same model.
Each evaluation drive is monitored on its reported days of 2024-2025; alarm when the martingale
reaches 1/alpha. Output: results/backblaze_cctm_alarms.parquet
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exp_main import FLEETS, day, load  # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
S = os.path.join(ROOT, "data", "store")
ALPHAS = [0.1, 0.05, 0.02, 0.01, 0.005, 0.002, 0.001]
CI_DELTA, DMAX, CLIP, K, WARM = 0.1, 0.5, 0.1, 1e-6, 10


def main():
    cfg = FLEETS["backblaze"]
    split, end = day(cfg["split"]), day(cfg["end"])
    _, ev = load("backblaze", ROOT)
    sets = pd.read_parquet(os.path.join(S, "sets.parquet"))
    models = sorted(sets["model"].unique())
    ncode = int(sets["code"].max()) + 1
    mcode = np.full(ncode, -1, np.int32)
    mcode[sets["code"]] = pd.Categorical(sets["model"], categories=models).codes
    fail_day = np.full(ncode, -1, np.int64)
    fail_day[sets["code"]] = sets["fail_day"]
    is_cal = np.zeros(ncode, bool)
    is_cal[sets.loc[sets["cal"], "code"]] = True
    is_eval = np.zeros(ncode, bool)
    is_eval[sets.loc[sets["eval"], "code"]] = True

    rows = []
    for k in range(8):
        b = pd.read_parquet(os.path.join(S, f"bucket_{k}.parquet"), columns=["code", "day"])
        c, d = b["code"].to_numpy(), b["day"].to_numpy()
        m = (is_cal[c] & (d < split)) | (is_eval[c] & (d >= split) & (d <= end))
        rows.append(b[m])
    rd = pd.concat(rows, ignore_index=True)
    x = ev[["code", "day", "x"]]
    rd = rd.merge(x, on=["code", "day"], how="left")
    rd["x"] = rd["x"].fillna(0.0)

    # reference sets per model
    ref = rd[is_cal[rd["code"].to_numpy()] & (rd["day"].to_numpy() < split)]
    n_ref, n0_ref, evs = {}, {}, {}
    for mi, g in ref.groupby(mcode[ref["code"].to_numpy()]):
        xs = g["x"].to_numpy()
        n_ref[mi], n0_ref[mi] = xs.size, int((xs == 0).sum())
        evs[mi] = np.sort(xs[xs > 0])
    print("reference drive-days", len(ref), flush=True)

    mon = rd[is_eval[rd["code"].to_numpy()]].sort_values(["code", "day"])
    fd = fail_day[mon["code"].to_numpy()]
    mon = mon[(fd < 0) | (mon["day"].to_numpy() <= fd)]
    codes, start = np.unique(mon["code"].to_numpy(), return_index=True)
    lens = np.diff(np.r_[start, len(mon)])
    T = int(lens.max())
    n = codes.size
    rng = np.random.default_rng(3)
    U = np.full((n, T), np.nan, np.float32)
    D = np.full((n, T), -1, np.int32)
    xs, ds, cs = mon["x"].to_numpy(), mon["day"].to_numpy(), mon["code"].to_numpy()
    pos = np.arange(len(mon)) - np.repeat(start, lens)
    row = np.repeat(np.arange(n), lens)
    u = np.empty(len(mon), np.float64)
    eps = {}
    for mi in np.unique(mcode[codes]):
        sel = mcode[cs] == mi
        nn, n0, e = n_ref[mi], n0_ref[mi], evs[mi]
        xv = xs[sel]
        lt = np.where(xv > 0, n0 + np.searchsorted(e, xv, side="left"), 0)
        eq = np.where(xv > 0, np.searchsorted(e, xv, side="right") - np.searchsorted(e, xv, side="left"), n0)
        u[sel] = (lt + rng.random(sel.sum()) * (1 + eq)) / (nn + 1)
        eps[mi] = np.sqrt(np.log(2 / CI_DELTA) / (2 * nn))
    U[row, pos] = u
    D[row, pos] = ds
    ep = np.array([eps[m] for m in mcode[codes]])

    # vectorised ONS over drives
    eta = np.zeros(n)
    a = np.ones(n)
    logw = np.zeros(n)
    first = {al: np.full(n, -1, np.int64) for al in ALPHAS}
    for t in range(T):
        ut = U[:, t].astype(np.float64)
        act = ~np.isnan(ut)
        if not act.any():
            continue
        if t >= WARM:
            e = np.where(np.abs(eta) < CLIP, 0.0, eta)
            bet = 1 + (e * (ut - 0.5) - np.sqrt(e ** 2 + K ** 2) * ep) / (0.5 + (1 + K) * ep)
            logw = np.where(act, logw + np.log(np.where(act, bet, 1.0)), logw)
            for al in ALPHAS:
                hit = act & (first[al] < 0) & (logw >= np.log(1 / al))
                first[al][hit] = D[hit, t]
        vdot = (eta * (ut - 0.5) - np.sqrt(eta ** 2 + K ** 2) * ep) / (0.5 + (1 + K) * ep)
        dv = (ut - 0.5 - eta * ep / np.sqrt(eta ** 2 + K ** 2)) / (0.5 + (1 + K) * ep)
        z = dv / (1 + vdot)
        a_new = a + z ** 2
        eta_new = np.clip(eta + (2 / (2 - np.log(3))) * z / a_new, -DMAX, DMAX)
        eta = np.where(act, eta_new, eta)
        a = np.where(act, a_new, a)
    out = pd.DataFrame({"code": codes})
    for al in ALPHAS:
        out[f"cctm@{al}"] = first[al]
    out.to_parquet(os.path.join(ROOT, "results", "backblaze_cctm_alarms.parquet"), index=False)
    h = fail_day[codes] < 0
    for al in ALPHAS:
        print(al, "FA", round(float((first[al][h] >= 0).mean()), 4), "flagged failures",
              round(float((first[al][~h] >= 0).mean()), 4), flush=True)


if __name__ == "__main__":
    main()
