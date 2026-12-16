"""Detection of each method interpolated at a given realised false-alarm rate (Backblaze evaluation sample).

Interpolation is linear in the logarithm of the realised false-alarm rate between the method's
nominal levels (levels with no flagged healthy drive are dropped). The target is the realised rate
of LEDGER at alpha = 0.01. A second table interpolates every comparator at the realised rate of
LEDGER-F (one fleet budget) at each nominal level, which gives the detection of a threshold chosen
after the fact to produce the same number of false alarms.
Outputs: results/backblaze_interp.csv, results/backblaze_interp_fleet.csv
"""
import os

import numpy as np
import pandas as pd

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")


def main():
    d = pd.read_csv(os.path.join(R, "backblaze_compare.csv"))
    x0 = float(d[(d.method == "ledger") & (d.alpha == 0.01)].fa_rate.iloc[0])
    rows = []
    for m, e in d[d.fa_rate > 0].groupby("method"):
        e = e.sort_values("fa_rate")
        if len(e) < 2 or not (e.fa_rate.min() <= x0 <= e.fa_rate.max()):
            rows.append(dict(method=m, target_fa=x0, det_interp=np.nan))
            continue
        rows.append(dict(method=m, target_fa=x0,
                         det_interp=float(np.interp(np.log(x0), np.log(e.fa_rate), e.det_rate))))
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(R, "backblaze_interp.csv"), index=False)
    print(out.round(4).to_string(index=False))

    rows = []
    lf = d[(d.method == "ledger_fleet") & d.alpha.notna()].sort_values("alpha", ascending=False)
    for _, r in lf.iterrows():
        row = dict(alpha=r.alpha, fa=r.fa_rate, ledger_fleet=r.det_rate)
        for m in ("xgb_li_retrain_ltt", "xgb_li_ltt", "cnn_ltt", "cctm", "ctmt", "ledger"):
            e = d[(d.method == m) & (d.fa_rate > 0)].sort_values("fa_rate")
            ok = e.fa_rate.min() <= r.fa_rate <= e.fa_rate.max()
            row[m] = float(np.interp(np.log(r.fa_rate), np.log(e.fa_rate), e.det_rate)) if ok else np.nan
        rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(R, "backblaze_interp_fleet.csv"), index=False)
    print(out.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
