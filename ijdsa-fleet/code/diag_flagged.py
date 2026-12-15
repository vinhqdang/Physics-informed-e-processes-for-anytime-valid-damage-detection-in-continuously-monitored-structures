"""Diagnostics for healthy drives flagged in monitoring: prior counter activity and early exit."""
import sys
import numpy as np
import pandas as pd
sys.path.insert(0, "code")
from exp_main import load, FLEETS, day
fleet = sys.argv[1]
cfg = FLEETS[fleet]
dr, ev = load(fleet, ".")
p = pd.read_parquet(f"results/{fleet}_paths.parquet")
cal = pd.read_csv(f"results/{fleet}_calibration.csv")
split, end = day(cfg["split"]), day(cfg["end"])
mx = p.groupby("code")["lw"].max()
dr["n_cal"] = dr[f"n_days_{cfg['calib_year']}"]
d = dr[dr.model.isin(cal.model) & (dr.failure == 0) & (dr[[f"n_days_{y}" for y in cfg["mon_years"]]].sum(axis=1) > 0)].copy()
d["flag"] = d.code.map(mx).fillna(-np.inf) >= np.log(100)
prior = ev[ev.day < split].groupby("code").size()
d["prior_events"] = d.code.map(prior).fillna(0)
d["prior"] = np.where(d.n_cal == 0, "new in monitoring", np.where(d.prior_events > 0, "events in calibration", "quiet in calibration"))
d["exit_early"] = d["last"] < end - 30
print(d.groupby("prior").agg(n=("flag", "size"), flagged=("flag", "sum"), rate=("flag", "mean")).to_string())
print(d.groupby("flag").agg(n=("flag", "size"), exit_early=("exit_early", "mean")).to_string())
nev = ev[ev.day >= split].groupby("code").size()
d["mon_events"] = d.code.map(nev).fillna(0)
print("flagged healthy: events in monitoring, quantiles", d.loc[d.flag, "mon_events"].quantile([.1, .5, .9]).to_dict())
