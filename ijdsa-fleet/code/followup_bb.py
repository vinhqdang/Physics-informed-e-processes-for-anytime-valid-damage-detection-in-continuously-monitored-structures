"""Follow-up of Backblaze drives flagged as "healthy false alarms" in 2024-2025.

Drives that had no recorded failure by 2025-12-31 and were still reporting in the last week of 2025
are followed through 2026 Q1-Q3. For each monitor and alpha: failure rate in 2026 of flagged vs
unflagged drives (relative risk), and the false-alarm rate after removing flagged drives that fail
in the follow-up (alarms that were early warnings rather than false alarms).
Output: results/backblaze_followup.csv
"""
import glob
import os
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exp_main import FLEETS, day  # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
D = os.path.join(ROOT, "data", "derived")
ALPHAS = [0.1, 0.05, 0.01, 0.001]


def main(methods=("pooled", "ctm", "ctmt", "ctmtl")):
    cfg = FLEETS["backblaze"]
    split, end = day(cfg["split"]), day(cfg["end"])
    dr = pd.read_parquet(os.path.join(D, "drives.parquet"))
    seen, failed, last26 = set(), set(), {}
    for f in sorted(glob.glob(os.path.join(D, "Q*_2026.parquet"))):
        t = pq.read_table(f, columns=["serial_number", "failure", "date"]).to_pandas()
        seen.update(t["serial_number"].unique())
        failed.update(t.loc[t["failure"] == 1, "serial_number"].unique())
        lt = t.groupby("serial_number")["date"].max()
        for s, d in lt.items():
            last26[s] = max(d, last26.get(s, d))
    print("2026 drives", len(seen), "failures", len(failed))
    rows = []
    for m in methods:
        cal = pd.read_csv(os.path.join(ROOT, "results", f"backblaze_{m}_calibration.csv"))
        p = pd.read_parquet(os.path.join(ROOT, "results", f"backblaze_{m}_paths.parquet"))
        mx = p.groupby("code")["lw"].max()
        risk = dr[dr["model"].isin(cal["model"]) & (dr["failure"] == 0) & (dr["last"] >= end - 7)].copy()
        risk["fail26"] = risk["drive_id"].isin(failed)
        risk["seen26"] = risk["drive_id"].isin(seen)
        risk["maxlw"] = risk["code"].map(mx).fillna(-np.inf)
        healthy_all = dr[dr["model"].isin(cal["model"]) & (dr["failure"] == 0)
                         & (dr[["n_days_2024", "n_days_2025"]].sum(axis=1) > 0)].copy()
        healthy_all["fail26"] = healthy_all["drive_id"].isin(failed)
        healthy_all["maxlw"] = healthy_all["code"].map(mx).fillna(-np.inf)
        for a in ALPHAS:
            fl = risk["maxlw"] >= np.log(1 / a)
            r1 = risk.loc[fl, "fail26"].mean() if fl.any() else np.nan
            r0 = risk.loc[~fl, "fail26"].mean()
            fh = healthy_all["maxlw"] >= np.log(1 / a)
            rows.append(dict(method=m, alpha=a, at_risk=len(risk), flagged=int(fl.sum()),
                             fail26_flagged=r1, fail26_unflagged=r0,
                             relative_risk=r1 / r0 if r0 > 0 else np.nan,
                             retired26_flagged=float((~risk.loc[fl, "seen26"]).mean()) if fl.any() else np.nan,
                             retired26_unflagged=float((~risk.loc[~fl, "seen26"]).mean()),
                             fa_rate=float(fh.mean()),
                             fa_rate_excl_fail26=float((fh & ~healthy_all["fail26"]).mean())))
    # horizon-calibrated comparators: an alarm day >= 0 means flagged during 2024-2025
    al = pd.read_parquet(os.path.join(ROOT, "results", "backblaze_baseline_alarms.parquet")).set_index("code")
    cal = pd.read_csv(os.path.join(ROOT, "results", "backblaze_ctmt_calibration.csv"))
    risk = dr[dr["model"].isin(cal["model"]) & (dr["failure"] == 0) & (dr["last"] >= end - 7)].copy()
    risk["fail26"] = risk["drive_id"].isin(failed)
    healthy_all = dr[dr["model"].isin(cal["model"]) & (dr["failure"] == 0)
                     & (dr[["n_days_2024", "n_days_2025"]].sum(axis=1) > 0)].copy()
    healthy_all["fail26"] = healthy_all["drive_id"].isin(failed)
    for col in al.columns:
        name, a = (col.split("@") + [np.nan])[:2]
        fl = risk["code"].map(al[col]).fillna(-1) >= 0
        fh = healthy_all["code"].map(al[col]).fillna(-1) >= 0
        r1, r0 = risk.loc[fl, "fail26"].mean(), risk.loc[~fl, "fail26"].mean()
        rows.append(dict(method=name, alpha=float(a), at_risk=len(risk), flagged=int(fl.sum()),
                         fail26_flagged=r1, fail26_unflagged=r0, relative_risk=r1 / r0,
                         fa_rate=float(fh.mean()), fa_rate_excl_fail26=float((fh & ~healthy_all["fail26"]).mean())))
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(ROOT, "results", "backblaze_followup.csv"), index=False)
    print(out.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
