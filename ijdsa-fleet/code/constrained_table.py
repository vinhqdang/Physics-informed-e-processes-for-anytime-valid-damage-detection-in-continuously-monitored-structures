"""Detection under a committed false-alarm budget on the Backblaze evaluation sample.

For each method and nominal level: detection if the realised false-alarm rate is at most the
level, otherwise the factor by which the level was exceeded. Also the number of levels met and
the worst ratio of realised to nominal rate.
Input: results/backblaze_compare.csv. Output: results/backblaze_constrained.csv
"""
import os

import pandas as pd

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
METHODS = ["ledger_fleet", "ledger", "ctmt", "cctm", "conformal_bh", "xgb_li_ltt", "xgb_li_retrain_ltt", "cnn_ltt", "pooled"]

d = pd.read_csv(os.path.join(R, "backblaze_compare.csv"))
d = d[d.method.isin(METHODS) & d.alpha.notna()].copy()
d["ratio"] = d.fa_rate / d.alpha
d["met"] = d.fa_rate <= d.alpha
rows = []
for m in METHODS:
    g = d[d.method == m].sort_values("alpha", ascending=False)
    r = dict(method=m, levels_met=int(g.met.sum()), worst_ratio=float(g.ratio.max()))
    for _, x in g.iterrows():
        r[f"det_{x.alpha:g}"] = round(100 * x.det_rate, 1) if x.met else None
        r[f"ratio_{x.alpha:g}"] = round(x.ratio, 2)
    rows.append(r)
out = pd.DataFrame(rows)
out.to_csv(os.path.join(R, "backblaze_constrained.csv"), index=False)
print(out.to_string())
