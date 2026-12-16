"""LEDGER with one budget for the whole fleet instead of one per drive model.

Same score, floor, refund window and spending function as ledger.py; the only change is that
all drives share a single ledger, so unused budget of one model can be spent on another.
Evaluated on the whole monitored fleet and on the common evaluation sample.
Outputs: results/backblaze_ledger_pooled.csv, results/backblaze_ledger_pooled_by_model.csv
(alpha = 0.01), results/backblaze_ledger_pooled_alarms.parquet
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import baselines_new  # noqa: E402
from exp_main import FLEETS, day  # noqa: E402
from ledger import DEFAULT, policy  # noqa: E402
from ledger_extra import ALPHAS, SA, R, ROOT, metrics, sorted_arrays  # noqa: E402


def main():
    split = day(FLEETS["backblaze"]["split"])
    sets = pd.read_parquet(os.path.join(SA, "sets.parquet"))
    ncode = int(sets["code"].max()) + 1
    fail_day = np.full(ncode, -1, np.int64)
    fail_day[sets["code"]] = sets["fail_day"]
    fleet = sets["mon"] & ~sets["trainh"]
    in_fleet = np.zeros(ncode, bool)
    in_fleet[sets.loc[fleet, "code"]] = True
    codes = sets.loc[fleet, "code"].to_numpy()
    ev = sets.loc[sets["eval"] & fleet, "code"].to_numpy()
    d, c, s = sorted_arrays(in_fleet)
    bounds = np.flatnonzero(np.r_[True, d[1:] != d[:-1], True])
    calmax_q = np.load(os.path.join(ROOT, "data", "store", "calmax_q.npy"))
    qstarts = np.array([day(f"{y}-{m:02d}-01") for y in (2024, 2025) for m in (1, 4, 7, 10)])
    baselines_new.ALPHAS = ALPHAS
    ltt = [baselines_new.thresholds(calmax_q[q][np.isfinite(calmax_q[q])]) for q in range(len(qstarts))]
    models = sorted(sets["model"].unique())
    mcode = np.full(ncode, -1, np.int64)
    mcode[sets["code"]] = pd.Categorical(sets["model"], categories=models).codes
    mzero = np.zeros(ncode, np.int64)
    rows, alarms = [], {}
    for a in ALPHAS:
        thr = np.array([ltt[q][("ltt", a)] for q in range(len(qstarts))])
        fl = policy(d, c, s, bounds, mzero, fail_day, 1, ncode, a, DEFAULT["Wc"], DEFAULT["lag"],
                    DEFAULT["tau0"], split,
                    floor_of_day=lambda tau: thr[np.searchsorted(qstarts, tau, side="right") - 1])
        alarms[f"ledger_fleet@{a:g}"] = fl[codes]
        if a == 0.01:
            pm = [dict(model=models[m], **metrics(fl, codes[mcode[codes] == m], fail_day))
                  for m in range(len(models)) if (mcode[codes] == m).any()]
            pd.DataFrame(pm).to_csv(os.path.join(R, "backblaze_ledger_pooled_by_model.csv"), index=False)
        for pop, cc in (("fleet", codes), ("eval", ev)):
            r = dict(variant="ledger_fleet", population=pop, alpha=a, **metrics(fl, cc, fail_day))
            rows.append(r)
            print(r, flush=True)
        pd.DataFrame(rows).to_csv(os.path.join(R, "backblaze_ledger_pooled.csv"), index=False)
    pd.DataFrame(dict(code=codes, **alarms)).to_parquet(os.path.join(R, "backblaze_ledger_pooled_alarms.parquet"))


if __name__ == "__main__":
    main()
