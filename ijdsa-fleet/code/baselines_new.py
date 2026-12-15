"""2025-2026 comparators on the Backblaze evaluation sample (drive sets from build_store.py).

B4  XGBoost on window features of Li et al. (2025): trained on 2023, threshold by quantile or
    Learn-then-Test on the per-drive maximum score of CAL drives over 2023, frozen for 2024-2025.
B3  Periodic retraining (Lyu et al., Empir. Softw. Eng. 2026): at the start of every quarter of
    2024-2025 the B4 model is retrained on the preceding 365 days and its LTT/quantile threshold is
    recalibrated on CAL drives over the same 365 days; it is used for that quarter only.
B2  Conformal anomaly detection with BH (Hennhoefer et al., PMLR 2026; nonconform 2.3): an isolation
    forest on the same features, split-conformal p-values against healthy CAL drive-days of 2023,
    Benjamini-Hochberg at level alpha over the evaluation drives reporting on each day.
Output: results/backblaze_new_alarms.parquet (first alarm day per drive, -1 if none) and caches in
data/store/.
"""
import os
import sys

import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.stats import beta as beta_dist
from sklearn.ensemble import IsolationForest
from nonconform import ConformalDetector, Split

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exp_main import FLEETS, day  # noqa: E402
from features_bb import FEATURES, as_frame, iter_features, prepare  # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
S = os.path.join(ROOT, "data", "store")
ALPHAS = [0.1, 0.05, 0.02, 0.01, 0.005, 0.002, 0.001]
W = 30
DELTA = 0.1
NB = 8
XGB = dict(n_estimators=300, max_depth=6, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
           tree_method="hist", enable_categorical=True, n_jobs=4, random_state=0)


def cp_ub(k, n, delta):
    return 1.0 if k >= n else float(beta_dist.ppf(1 - delta, k + 1, n - k))


def thresholds(m):
    """Quantile and LTT thresholds for each alpha from per-drive maxima m."""
    m = np.asarray(m)
    n = m.size
    grid = np.unique(np.quantile(m, np.linspace(0.5, 1.0, 4001)))
    out = {}
    for a in ALPHAS:
        out[("quantile", a)] = float(np.quantile(m, 1 - a))
        lam = np.inf
        for v in grid[::-1]:
            if cp_ub(int((m >= v).sum()), n, DELTA) <= a:
                lam = v
            else:
                break
        out[("ltt", a)] = float(lam)
    return out


def load_bucket(k):
    return pd.read_parquet(os.path.join(S, f"bucket_{k}.parquet"))


def main():
    cfg = FLEETS["backblaze"]
    split, end = day(cfg["split"]), day(cfg["end"])
    sets = pd.read_parquet(os.path.join(S, "sets.parquet"))
    models = sorted(sets["model"].unique())
    ncode = int(sets["code"].max()) + 1
    fail_day = np.full(ncode, -1, np.int64)
    fail_day[sets["code"]] = sets["fail_day"]
    mcode = np.full(ncode, -1, np.int16)
    mcode[sets["code"]] = pd.Categorical(sets["model"], categories=models).codes
    flags = {c: np.zeros(ncode, bool) for c in ("eval", "trainh", "cal", "fail")}
    for c in flags:
        flags[c][sets["code"]] = sets[c].to_numpy()
    qstarts = [day(f"{y}-{m:02d}-01") for y in (2024, 2025) for m in (1, 4, 7, 10)] + [end + 1]
    rng = np.random.default_rng(2)

    # ---------------- pass 1: training and conformal caches ----------------
    tr_path, nc_path = os.path.join(S, "train_cache.parquet"), os.path.join(S, "nc_cache.parquet")
    if not os.path.exists(tr_path):
        tr, nc = [], []
        for k in range(NB):
            b = load_bucket(k)
            v, start = prepare(b)
            code, d = b["code"].to_numpy(), b["day"].to_numpy()
            cap = b["capacity_tb"].fillna(0).to_numpy(np.float32)
            fd = fail_day[code]
            pos = flags["fail"][code] & (fd >= 0) & (d <= fd) & (d > fd - W)
            neg = flags["trainh"][code] & (rng.random(len(code)) < 0.03)
            rows = np.flatnonzero(pos | neg)
            X = np.concatenate([x for _, x in iter_features(v, start, rows, cap)])
            f = pd.DataFrame(X, columns=FEATURES)
            f["code"], f["day"], f["y"] = code[rows], d[rows], pos[rows].astype(np.int8)
            tr.append(f)
            ncr = np.flatnonzero(flags["cal"][code] & (d < split) & (rng.random(len(code)) < 0.25))
            X = np.concatenate([x for _, x in iter_features(v, start, ncr, cap)])
            g = pd.DataFrame(X, columns=FEATURES)
            g["code"] = code[ncr]
            nc.append(g)
            print("pass1 bucket", k, len(rows), int(pos[rows].sum()), len(ncr), flush=True)
            del b, v, start
        pd.concat(tr, ignore_index=True).to_parquet(tr_path, index=False)
        pd.concat(nc, ignore_index=True).to_parquet(nc_path, index=False)
    tr = pd.read_parquet(tr_path)
    nc = pd.read_parquet(nc_path)

    def fit(mask):
        X = as_frame(tr.loc[mask, FEATURES].to_numpy(np.float32), mcode[tr.loc[mask, "code"]], models)
        y = tr.loc[mask, "y"].to_numpy()
        clf = xgb.XGBClassifier(scale_pos_weight=float((y == 0).sum() / max(1, y.sum())), **XGB)
        clf.fit(X, y)
        return clf

    fdt = fail_day[tr["code"].to_numpy()]
    base = fit(tr["day"].to_numpy() < split)
    print("base model trained", flush=True)
    qmodels = []
    for qs in qstarts[:-1]:
        dd = tr["day"].to_numpy()
        m = (dd >= qs - 365) & (dd < qs) & ((tr["y"].to_numpy() == 0) | (fdt < qs))
        qmodels.append(fit(m))
        print("quarter model", qs, int(m.sum()), flush=True)

    # conformal anomaly detector: isolation forest fitted on 200k rows, calibrated on the rest
    Xnc = nc[FEATURES].to_numpy(np.float32)
    perm = rng.permutation(len(Xnc))
    n_fit = 200_000
    det = ConformalDetector(IsolationForest(n_estimators=200, max_samples=4096, random_state=0, n_jobs=4),
                            strategy=Split(n_calib=len(Xnc) - n_fit), seed=0)
    det.fit(Xnc[perm])
    print("conformal detector: fit", n_fit, "calibration", len(Xnc) - n_fit, flush=True)
    del nc, Xnc

    # ---------------- pass 2: scores ----------------
    calmax_base = np.full(ncode, -np.inf)
    calmax_q = np.full((len(qmodels), ncode), -np.inf)
    ev_parts = []
    for k in range(NB):
        b = load_bucket(k)
        v, start = prepare(b)
        code, d = b["code"].to_numpy(), b["day"].to_numpy()
        cap = b["capacity_tb"].fillna(0).to_numpy(np.float32)
        fd = fail_day[code]
        crow = np.flatnonzero(flags["cal"][code])
        erow = np.flatnonzero(flags["eval"][code] & (d >= split) & (d <= end) & ((fd < 0) | (d <= fd)))
        for r, X in iter_features(v, start, crow, cap):
            F = as_frame(X, mcode[code[r]], models)
            c, dd = code[r], d[r]
            m = dd < split
            if m.any():
                np.maximum.at(calmax_base, c[m], base.predict_proba(F[m])[:, 1])
            for q, qs in enumerate(qstarts[:-1]):
                m = (dd >= qs - 365) & (dd < qs)
                if m.any():
                    np.maximum.at(calmax_q[q], c[m], qmodels[q].predict_proba(F[m])[:, 1])
        for r, X in iter_features(v, start, erow, cap):
            F = as_frame(X, mcode[code[r]], models)
            dd = d[r]
            sq = np.empty(r.size, np.float32)
            qi = np.searchsorted(qstarts, dd, side="right") - 1
            for q in np.unique(qi):
                m = qi == q
                sq[m] = qmodels[q].predict_proba(F[m])[:, 1]
            ev_parts.append(pd.DataFrame({"code": code[r], "day": dd,
                                          "s_base": base.predict_proba(F)[:, 1].astype(np.float32),
                                          "s_q": sq, "q": qi.astype(np.int8),
                                          "p_nc": np.asarray(det.compute_p_values(X), np.float32)}))
        print("pass2 bucket", k, len(crow), len(erow), flush=True)
        del b, v, start
    ev = pd.concat(ev_parts, ignore_index=True)
    ev.to_parquet(os.path.join(S, "eval_scores.parquet"), index=False)
    np.save(os.path.join(S, "calmax_base.npy"), calmax_base)
    np.save(os.path.join(S, "calmax_q.npy"), calmax_q)

    # ---------------- thresholds and first alarms ----------------
    eval_codes = np.flatnonzero(flags["eval"])
    alarms = pd.DataFrame({"code": eval_codes})
    tb = thresholds(calmax_base[np.isfinite(calmax_base)])
    tq = [thresholds(calmax_q[q][np.isfinite(calmax_q[q])]) for q in range(len(qmodels))]
    print("CAL drives with 2023 data", int(np.isfinite(calmax_base).sum()), flush=True)
    ev = ev.sort_values(["code", "day"])
    c, dd = ev["code"].to_numpy(), ev["day"].to_numpy()

    def first_day(hit):
        s = pd.Series(dd[hit]).groupby(c[hit]).min()
        out = np.full(ncode, -1, np.int64)
        out[s.index.to_numpy()] = s.to_numpy()
        return out[eval_codes]

    sb, sq, qi = ev["s_base"].to_numpy(), ev["s_q"].to_numpy(), ev["q"].to_numpy()
    for kind in ("quantile", "ltt"):
        for a in ALPHAS:
            alarms[f"xgb_li_{kind}@{a}"] = first_day(sb >= tb[(kind, a)])
            thr = np.array([tq[q][(kind, a)] for q in range(len(qmodels))])
            alarms[f"xgb_li_retrain_{kind}@{a}"] = first_day(sq >= thr[qi])
    # BH per day over evaluation drives
    p = ev["p_nc"].to_numpy()
    order = np.lexsort((p, dd))
    ds, ps = dd[order], p[order]
    bounds = np.flatnonzero(np.r_[True, ds[1:] != ds[:-1], True])
    for a in ALPHAS:
        hit = np.zeros(len(p), bool)
        for i0, i1 in zip(bounds[:-1], bounds[1:]):
            m = i1 - i0
            ok = np.flatnonzero(ps[i0:i1] <= a * np.arange(1, m + 1) / m)
            if ok.size:
                hit[order[i0:i0 + ok.max() + 1]] = True
        alarms[f"conformal_bh@{a}"] = first_day(hit)
    alarms.to_parquet(os.path.join(ROOT, "results", "backblaze_new_alarms.parquet"), index=False)
    print("thresholds base", {f"{k[0]}@{k[1]}": round(v, 4) for k, v in tb.items()}, flush=True)


if __name__ == "__main__":
    main()
