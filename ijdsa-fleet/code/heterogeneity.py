"""Between-drive heterogeneity of event rates within drive models (Backblaze, calibration year 2023).

For drives of the 29 monitored models that reported in 2023 and never failed in 2023-2025, count the
event days in 2023 (an increase of SMART 5, 187, 197 or 198). Under a common event rate per model the
counts would be close to Poisson; we report the share of drives with any event, the share expected
under a Poisson model with the model's mean rate, the variance-to-mean ratio, and the share of all
events contributed by the top 1% of drives. Output: results/backblaze_heterogeneity.csv
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exp_main import day  # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
D = os.path.join(ROOT, "data", "derived")


def main():
    dr = pd.read_parquet(os.path.join(D, "drives.parquet"))
    mon = pd.read_parquet(os.path.join(ROOT, "data", "store_all", "sets.parquet"))
    models = set(mon.loc[mon["mon"], "model"].unique())
    ev = pd.read_parquet(os.path.join(D, "events.parquet"))
    c = ["smart_5_raw", "smart_187_raw", "smart_197_raw", "smart_198_raw"]
    ev = ev[(ev[c] > 0).any(axis=1) & (ev["day"] < day("2024-01-01"))]
    n_ev = ev.groupby("code").size()
    h = dr[(dr["model"].isin(models)) & (dr["n_days_2023"] > 0) & (dr["failure"] == 0)].copy()
    h["events"] = n_ev.reindex(h["code"]).fillna(0).to_numpy()
    rows = []
    for m, g in h.groupby("model"):
        if len(g) < 500:
            continue
        lam = g["events"].sum() / g["n_days_2023"].sum()
        k = np.sort(g["events"].to_numpy())[::-1]
        top = max(1, int(round(0.01 * k.size)))
        rows.append(dict(model=m, drives=len(g), mean_events=k.mean(), any_event=(k > 0).mean(),
                         poisson_any=float(np.mean(1 - np.exp(-lam * g["n_days_2023"].to_numpy()))),
                         var_mean=k.var() / k.mean() if k.mean() > 0 else np.nan,
                         top1_share=k[:top].sum() / k.sum() if k.sum() > 0 else np.nan))
    out = pd.DataFrame(rows).sort_values("drives", ascending=False)
    out.to_csv(os.path.join(ROOT, "results", "backblaze_heterogeneity.csv"), index=False)
    print(out.round(4).to_string(index=False))
    print("pooled any", (h.events > 0).mean(), "drives", len(h))


if __name__ == "__main__":
    main()
