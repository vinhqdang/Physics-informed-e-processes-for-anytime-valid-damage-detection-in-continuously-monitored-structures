"""Time profile of alarms on the Backblaze evaluation sample at alpha = 0.01.

For each method: share of healthy evaluation drives flagged by the end of each month of 2024-2025
(the horizon effect), and the lead times of detected failures.
Outputs: results/backblaze_time_profile.csv, results/backblaze_leads.csv
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exp_main import FLEETS, alarm_day, day, shortfall  # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
R = os.path.join(ROOT, "results")
A = 0.01
METHODS = ["ledger", "ctmt", "cctm", "conformal_bh", "xgb_li_ltt", "xgb_li_retrain_ltt", "cnn_ltt", "pooled"]


def main():
    split, end = day(FLEETS["backblaze"]["split"]), day(FLEETS["backblaze"]["end"])
    sets = pd.read_parquet(os.path.join(ROOT, "data", "store", "sets.parquet"))
    ev = sets[sets["eval"]]
    codes, fd = ev["code"].to_numpy(), ev["fail_day"].to_numpy()
    healthy = fd < 0
    cols = {}
    for m in ("ctmt", "pooled"):
        p = pd.read_parquet(os.path.join(R, f"backblaze_{m}_paths.parquet")).sort_values(["code", "day"])
        cols[m] = alarm_day(p, codes, np.full(codes.size, np.log(1 / A)))
    for f in ("backblaze_new_alarms.parquet", "backblaze_cctm_alarms.parquet", "cnn_alarms.parquet",
              "backblaze_ledger_alarms.parquet"):
        al = pd.read_parquet(os.path.join(R, f)).set_index("code")
        for m in METHODS:
            c = f"{m}@{A}"
            if c in al.columns:
                cols[m] = al[c].reindex(codes).fillna(-1).to_numpy().astype(np.int64)
    months = pd.date_range("2024-01-31", "2025-12-31", freq="ME")
    mdays = np.array([day(str(x.date())) for x in months])
    prof, leads = [], []
    for m in METHODS:
        ad = cols[m]
        h = ad[healthy]
        for x, t in zip(months, mdays):
            prof.append(dict(method=m, month=str(x.date()), months=(t - split + 1) / 30.44,
                             fa=float(((h >= 0) & (h <= t)).mean())))
        _, lead = shortfall(fd[~healthy], ad[~healthy], 30)
        leads.append(pd.DataFrame(dict(method=m, lead=lead[lead >= 0])))
    pd.DataFrame(prof).to_csv(os.path.join(R, "backblaze_time_profile.csv"), index=False)
    L = pd.concat(leads)
    L.to_csv(os.path.join(R, "backblaze_leads.csv"), index=False)
    p = pd.DataFrame(prof)
    print(p[p.month.isin(["2024-06-30", "2024-12-31", "2025-06-30", "2025-12-31"])].pivot(index="method", columns="month", values="fa").round(4))
    print(L.groupby("method").lead.describe(percentiles=[.25, .5, .75]).round(1))


if __name__ == "__main__":
    main()
