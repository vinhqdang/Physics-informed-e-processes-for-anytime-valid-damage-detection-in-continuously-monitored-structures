"""Daily failure scores for every monitored Backblaze drive (input of the fleet alarm policy).

The score is the window-feature XGBoost of Li et al. (2025), retrained at the start of each quarter of
2024-2025 on the preceding 365 days (as in baselines_new.py: same training cache, seeds and
parameters, so the models are identical). Each drive-day of 2024-2025 up to the failure day is scored
with the model of its quarter. Output: data/store_all/scores_{k}.parquet (code, day, s).
"""
import os
import sys

import numpy as np
import pandas as pd
import xgboost as xgb

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exp_main import FLEETS, day  # noqa: E402
from features_bb import FEATURES, as_frame, iter_features, prepare  # noqa: E402
from baselines_new import XGB  # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
S = os.path.join(ROOT, "data", "store")
SA = os.path.join(ROOT, "data", "store_all")
NB = 16


def main():
    cfg = FLEETS["backblaze"]
    split, end = day(cfg["split"]), day(cfg["end"])
    sets = pd.read_parquet(os.path.join(SA, "sets.parquet"))
    models = sorted(sets["model"].unique())
    ncode = int(sets["code"].max()) + 1
    fail_day = np.full(ncode, -1, np.int64)
    fail_day[sets["code"]] = sets["fail_day"]
    mcode = np.full(ncode, -1, np.int16)
    mcode[sets["code"]] = pd.Categorical(sets["model"], categories=models).codes
    mon = np.zeros(ncode, bool)
    mon[sets.loc[sets["mon"], "code"]] = True
    qstarts = [day(f"{y}-{m:02d}-01") for y in (2024, 2025) for m in (1, 4, 7, 10)] + [end + 1]

    tr = pd.read_parquet(os.path.join(S, "train_cache.parquet"))
    fdt = fail_day[tr["code"].to_numpy()]
    qmodels = []
    for qs in qstarts[:-1]:
        dd = tr["day"].to_numpy()
        m = (dd >= qs - 365) & (dd < qs) & ((tr["y"].to_numpy() == 0) | (fdt < qs))
        X = as_frame(tr.loc[m, FEATURES].to_numpy(np.float32), mcode[tr.loc[m, "code"]], models)
        y = tr.loc[m, "y"].to_numpy()
        clf = xgb.XGBClassifier(scale_pos_weight=float((y == 0).sum() / max(1, y.sum())), **XGB)
        clf.fit(X, y)
        qmodels.append(clf)
        print("quarter model", qs, int(m.sum()), flush=True)
    del tr

    for k in range(NB):
        out_fn = os.path.join(SA, f"scores_{k}.parquet")
        if os.path.exists(out_fn):
            continue
        b = pd.read_parquet(os.path.join(SA, f"bucket_{k}.parquet"))
        v, start = prepare(b)
        code, d = b["code"].to_numpy(), b["day"].to_numpy()
        cap = b["capacity_tb"].fillna(0).to_numpy(np.float32)
        fd = fail_day[code]
        rows = np.flatnonzero(mon[code] & (d >= split) & (d <= end) & ((fd < 0) | (d <= fd)))
        parts = []
        for r, X in iter_features(v, start, rows, cap):
            F = as_frame(X, mcode[code[r]], models)
            qi = np.searchsorted(qstarts, d[r], side="right") - 1
            s = np.empty(r.size, np.float32)
            for q in np.unique(qi):
                m = qi == q
                s[m] = qmodels[q].predict_proba(F[m])[:, 1]
            parts.append(pd.DataFrame({"code": code[r].astype(np.int32), "day": d[r].astype(np.int32), "s": s}))
        pd.concat(parts, ignore_index=True).to_parquet(out_fn, index=False)
        print("scored bucket", k, len(rows), flush=True)
        del b, v, start, parts


if __name__ == "__main__":
    main()
