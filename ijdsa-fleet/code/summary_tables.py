"""Per-alpha false-alarm and detection summary for the e-process monitors (common alpha per drive).

Output: results/<fleet>_summary.csv with method, alpha, fa_rate, det_rate, median and quartile lead
time (days from first alarm to recorded failure), for pooled, ctm and ctmr.
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exp_main import FLEETS, load, day, alarm_day  # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
ALPHAS = [0.2, 0.1, 0.05, 0.02, 0.01, 0.005, 0.002, 0.001]


def main(fleet):
    cfg = FLEETS[fleet]
    split = day(cfg["split"])
    dr, _ = load(fleet, ROOT)
    mon_cols = [f"n_days_{y}" for y in cfg["mon_years"]]
    rows = []
    for m in ("pooled", "ctm", "ctmt", "ctmtl"):
        cal = pd.read_csv(os.path.join(ROOT, "results", f"{fleet}_{m}_calibration.csv"))
        p = pd.read_parquet(os.path.join(ROOT, "results", f"{fleet}_{m}_paths.parquet"))
        mon = dr[dr["model"].isin(cal["model"]) & (dr[mon_cols].sum(axis=1) > 0)
                 & ((dr["fail_day"] < 0) | (dr["fail_day"] >= split))]
        codes = mon["code"].to_numpy()
        healthy = mon["fail_day"].to_numpy() < 0
        fd = mon["fail_day"].to_numpy()
        for a in ALPHAS:
            ad = alarm_day(p, codes, np.full(len(codes), np.log(1 / a)))
            det = (~healthy) & (ad >= 0) & (ad <= fd)
            lead = (fd - ad)[det]
            rows.append(dict(method=m, alpha=a, fa_rate=float((ad[healthy] >= 0).mean()),
                             det_rate=float(det.sum() / (~healthy).sum()),
                             lead_q25=float(np.percentile(lead, 25)) if lead.size else np.nan,
                             lead_median=float(np.median(lead)) if lead.size else np.nan,
                             lead_q75=float(np.percentile(lead, 75)) if lead.size else np.nan))
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(ROOT, "results", f"{fleet}_summary.csv"), index=False)
    print(out.round(4).to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "backblaze")
