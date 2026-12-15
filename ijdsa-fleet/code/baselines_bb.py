"""Horizon-calibrated comparators on Backblaze (RQ3).

1. SMART rule: alarm on the first day in monitoring with an increase of a critical counter
   (5, 187, 197, 198), as in common operational practice.
2. XGBoost daily classifier (label: failure within 30 days), trained on 2023: half of the healthy
   drives give training negatives, the other half calibrate the alarm threshold.
   - quantile threshold: (1 - alpha) quantile of the per-drive maximum score over 2023;
   - Learn-then-Test (Angelopoulos et al. 2025): smallest threshold on a grid whose binomial
     upper confidence bound (level 1 - delta) on the share of healthy drives flagged within the
     one-year horizon is <= alpha (fixed-sequence testing from the largest threshold down).
   Thresholds are then frozen for two years of monitoring (2024-2025).
Output: results/backblaze_baselines.csv
"""
import os
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import xgboost as xgb
from scipy.stats import beta as beta_dist

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exp_main import FLEETS, load, day, shortfall  # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
D = os.path.join(ROOT, "data", "derived")
FEAT = ["capacity_tb"] + [f"smart_{k}_raw" for k in (5, 9, 187, 188, 194, 197, 198, 199)]
ALPHAS = [0.1, 0.05, 0.01, 0.001]
W = 30
DELTA = 0.1


def quarter_files(years):
    return [os.path.join(D, f"Q{q}_{y}.parquet") for y in years for q in (1, 2, 3, 4)]


def frames(files, cols):
    for f in files:
        pf = pq.ParquetFile(f)
        for rg in range(0, pf.num_row_groups, 10):
            yield pf.read_row_groups(list(range(rg, min(rg + 10, pf.num_row_groups))),
                                     columns=cols).to_pandas()


def prep(df, index, models):
    code = index.get_indexer(df["serial_number"])
    X = df[FEAT].astype(np.float32)
    X["model"] = pd.Categorical(df["model"].where(df["model"].isin(models)), categories=models)
    dd = df["date"].values.astype("datetime64[D]").astype(np.int64)
    return code, X, dd


def clopper_pearson_ub(k, n, delta):
    return 1.0 if k >= n else float(beta_dist.ppf(1 - delta, k + 1, n - k))


def main():
    cfg = FLEETS["backblaze"]
    split, end = day(cfg["split"]), day(cfg["end"])
    dr, ev = load("backblaze", ROOT)
    cal = pd.read_csv(os.path.join(ROOT, "results", "backblaze_ctmt_calibration.csv"))
    models = list(cal["model"])
    index = pd.Index(dr["drive_id"])
    code_of = dr.set_index("drive_id")["code"]
    ncode = int(dr["code"].max()) + 1
    fail_day = np.full(ncode, -1, dtype=np.int64)
    fail_day[dr["code"]] = dr["fail_day"]
    is_model = np.zeros(ncode, dtype=bool)
    is_model[dr.loc[dr["model"].isin(models), "code"]] = True
    rng = np.random.default_rng(0)
    half = rng.random(ncode) < 0.5          # True: training half (healthy drives)
    # dr codes equal row positions of index? map explicitly
    pos2code = dr["code"].to_numpy()

    # ---- training set from 2023 ----
    Xs, ys = [], []
    cols = ["date", "serial_number", "model"] + FEAT
    for df in frames(quarter_files([2023]), cols):
        code, X, dd = prep(df, index, models)
        code = pos2code[code]
        fd = fail_day[code]
        ok = is_model[code]
        pos = ok & (fd >= 0) & (fd < split) & (dd <= fd) & (dd > fd - W)
        neg = ok & (fd < 0) & half[code] & (rng.random(len(code)) < 0.03)
        sel = pos | neg
        Xs.append(X[sel])
        ys.append(pos[sel].astype(np.int8))
    Xtr = pd.concat(Xs, ignore_index=True)
    ytr = np.concatenate(ys)
    print("train rows", len(ytr), "positives", int(ytr.sum()), flush=True)
    clf = xgb.XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.05, subsample=0.8,
                            colsample_bytree=0.8, tree_method="hist", enable_categorical=True,
                            scale_pos_weight=float((ytr == 0).sum() / max(1, ytr.sum())),
                            n_jobs=4)
    clf.fit(Xtr, ytr)
    del Xs, Xtr

    # ---- calibration: per-drive max score over 2023, calibration-half healthy drives ----
    maxs = np.full(ncode, -np.inf)
    for df in frames(quarter_files([2023]), cols):
        code, X, dd = prep(df, index, models)
        code = pos2code[code]
        sel = is_model[code] & (fail_day[code] < 0) & ~half[code]
        if not sel.any():
            continue
        s = clf.predict_proba(X[sel])[:, 1]
        np.maximum.at(maxs, code[sel], s)
    cal_scores = maxs[np.isfinite(maxs)]
    n = cal_scores.size
    grid = np.unique(np.quantile(cal_scores, np.linspace(0.5, 1.0, 2001)))
    thr = {}
    for a in ALPHAS:
        thr[("xgb_quantile", a)] = float(np.quantile(cal_scores, 1 - a))
        lam = None
        for g in grid[::-1]:                     # fixed sequence from the largest threshold
            k = int((cal_scores >= g).sum())
            if clopper_pearson_ub(k, n, DELTA) <= a:
                lam = g
            else:
                break
        thr[("xgb_ltt", a)] = float(lam if lam is not None else np.inf)
    print("calibration drives", n, {f"{k[0]}@{k[1]}": round(v, 4) for k, v in thr.items()}, flush=True)

    # ---- monitoring 2024-2025: first day above each threshold ----
    keys = list(thr)
    tv = np.array([thr[k] for k in keys])
    first = np.full((ncode, len(keys)), np.iinfo(np.int64).max, dtype=np.int64)
    mon_codes = dr.loc[dr["model"].isin(models) & ((dr["fail_day"] < 0) | (dr["fail_day"] >= split))
                       & (dr[["n_days_2024", "n_days_2025"]].sum(axis=1) > 0), "code"].to_numpy()
    in_mon = np.zeros(ncode, dtype=bool)
    in_mon[mon_codes] = True
    for df in frames(quarter_files([2024, 2025]), cols):
        code, X, dd = prep(df, index, models)
        code = pos2code[code]
        fd = fail_day[code]
        sel = in_mon[code] & ((fd < 0) | (dd <= fd))
        if not sel.any():
            continue
        s = clf.predict_proba(X[sel])[:, 1]
        c, d = code[sel], dd[sel]
        for j in range(len(keys)):
            hit = s >= tv[j]
            if hit.any():
                np.minimum.at(first[:, j], c[hit], d[hit])
    first[first == np.iinfo(np.int64).max] = -1

    # ---- SMART rule from events ----
    mev = ev[(ev["day"] >= split) & ev["code"].isin(mon_codes)]
    smart_first = mev.groupby("code")["day"].min()
    rule = np.full(ncode, -1, dtype=np.int64)
    rule[smart_first.index.to_numpy()] = smart_first.to_numpy()

    # ---- evaluate ----
    healthy = fail_day[mon_codes] < 0
    fd = fail_day[mon_codes]
    rows = []

    def summarise(name, a, ad):
        flagged = ad >= 0
        sf, lead = shortfall(fd[~healthy], ad[~healthy], W)
        det = lead >= 0
        rows.append(dict(method=name, alpha=a, healthy=int(healthy.sum()),
                         fa_rate=float(flagged[healthy].mean()), failures=int((~healthy).sum()),
                         det_rate=float(det.mean()),
                         median_lead=float(np.median(lead[det])) if det.any() else np.nan,
                         shortfall_days=float(sf.sum())))

    alarms = pd.DataFrame({"code": mon_codes, "smart_rule": rule[mon_codes]})
    for j, k in enumerate(keys):
        alarms[f"{k[0]}@{k[1]}"] = first[mon_codes, j]
    alarms.to_parquet(os.path.join(ROOT, "results", "backblaze_baseline_alarms.parquet"), index=False)
    summarise("smart_rule", np.nan, rule[mon_codes])
    for j, k in enumerate(keys):
        summarise(k[0], k[1], first[mon_codes, j])
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(ROOT, "results", "backblaze_baselines.csv"), index=False)
    print(out.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
