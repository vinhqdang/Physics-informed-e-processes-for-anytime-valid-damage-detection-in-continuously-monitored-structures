"""All monitors and comparators on the common Backblaze evaluation sample (build_store.py).

Realised false-alarm rate among healthy evaluation drives, share of failures flagged before
failure, median lead time, and the 2026 follow-up (failure rate of flagged vs unflagged drives
still reporting at the end of 2025). Output: results/backblaze_compare.csv
"""
import glob
import os
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exp_main import FLEETS, alarm_day, day, shortfall  # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
R = os.path.join(ROOT, "results")
D = os.path.join(ROOT, "data", "derived")
ALPHAS = [0.1, 0.05, 0.02, 0.01, 0.005, 0.002, 0.001]


def main():
    end = day(FLEETS["backblaze"]["end"])
    sets = pd.read_parquet(os.path.join(ROOT, "data", "store", "sets.parquet"))
    ev = sets[sets["eval"]].copy()
    dr = pd.read_parquet(os.path.join(D, "drives.parquet")).set_index("code")
    ev["last"] = dr.loc[ev["code"], "last"].to_numpy()
    ev["drive_id"] = dr.loc[ev["code"], "drive_id"].to_numpy()
    failed26 = set()
    for f in sorted(glob.glob(os.path.join(D, "Q*_2026.parquet"))):
        t = pq.read_table(f, columns=["serial_number", "failure"]).to_pandas()
        failed26.update(t.loc[t["failure"] == 1, "serial_number"].unique())
    ev["fail26"] = ev["drive_id"].isin(failed26)
    codes = ev["code"].to_numpy()
    fd = ev["fail_day"].to_numpy()
    healthy = fd < 0
    risk = healthy & (ev["last"].to_numpy() >= end - 7)
    f26 = ev["fail26"].to_numpy()

    cols = {}
    for m in ("ctmt", "ctm", "pooled"):
        p = pd.read_parquet(os.path.join(R, f"backblaze_{m}_paths.parquet")).sort_values(["code", "day"])
        for a in ALPHAS:
            cols[(m, a)] = alarm_day(p, codes, np.full(codes.size, np.log(1 / a)))
    for f in ("backblaze_baseline_alarms.parquet", "backblaze_new_alarms.parquet",
              "backblaze_cctm_alarms.parquet", "cnn_alarms.parquet", "backblaze_ledger_alarms.parquet",
              "backblaze_ledger_pooled_alarms.parquet"):
        path = os.path.join(R, f)
        if not os.path.exists(path):
            print("missing", f)
            continue
        al = pd.read_parquet(path).set_index("code")
        for c in al.columns:
            name, a = (c.split("@") + [np.nan])[:2]
            cols[(name, float(a))] = al[c].reindex(codes).fillna(-1).to_numpy().astype(np.int64)

    rows = []
    for (name, a), ad in cols.items():
        flagged = ad >= 0
        _, lead = shortfall(fd[~healthy], ad[~healthy], 30)
        det = lead >= 0
        r1 = f26[risk & flagged].mean() if (risk & flagged).any() else np.nan
        r0 = f26[risk & ~flagged].mean()
        rows.append(dict(method=name, alpha=a, n_healthy=int(healthy.sum()), n_fail=int((~healthy).sum()),
                         fa_rate=float(flagged[healthy].mean()), det_rate=float(det.mean()),
                         median_lead=float(np.median(lead[det])) if det.any() else np.nan,
                         at_risk=int(risk.sum()), flagged_risk=int((risk & flagged).sum()),
                         fail26_flagged=r1, fail26_unflagged=r0, rr=r1 / r0 if r0 > 0 else np.nan,
                         fa_excl_fail26=float((flagged & healthy & ~f26).sum() / healthy.sum())))
    out = pd.DataFrame(rows).sort_values(["method", "alpha"])
    out.to_csv(os.path.join(R, "backblaze_compare.csv"), index=False)
    with pd.option_context("display.width", 200, "display.max_rows", 200):
        print(out.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
