"""Compact daily SMART store for the 2025-2026 comparators on Backblaze.

Drive sets (seed 1), all restricted to the monitored models:
  EVAL   all monitored drives that failed in 2024-2025 and a random 25% of monitored healthy drives;
  TRAINH 25,000 healthy drives not in EVAL (training negatives);
  CAL    30,000 healthy drives not in EVAL or TRAINH (threshold calibration);
  FAIL   every drive of these models with a recorded failure (training positives).
"Healthy" means no recorded failure up to 2025-12-31. For each drive in the union all daily rows of
2023-2025 are written, sorted by (code, day), in 8 buckets by code % 8.
Output: data/store/bucket_{k}.parquet and data/store/sets.parquet
"""
import os
import sys

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exp_main import FLEETS, day  # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
D = os.path.join(ROOT, "data", "derived")
OUT = os.path.join(ROOT, "data", "store")
ATTR = [f"smart_{k}_raw" for k in (5, 9, 187, 188, 194, 197, 198, 199)]
NB = 8


def drive_sets():
    cfg = FLEETS["backblaze"]
    split = day(cfg["split"])
    dr = pd.read_parquet(os.path.join(D, "drives.parquet"))
    models = list(pd.read_csv(os.path.join(ROOT, "results", "backblaze_ctmt_calibration.csv"))["model"])
    dr = dr[dr["model"].isin(models)].copy()
    rng = np.random.default_rng(1)
    u = rng.random(len(dr))
    present = dr[["n_days_2024", "n_days_2025"]].sum(axis=1) > 0
    mon = present & ((dr["fail_day"] < 0) | (dr["fail_day"] >= split))
    healthy = dr["fail_day"] < 0
    ev = mon & (~healthy | (u < 0.25))
    pool = dr.index[healthy & ~ev]
    perm = rng.permutation(pool)
    trh = set(perm[:25000])
    cal = set(perm[25000:55000])
    s = pd.DataFrame({"code": dr["code"], "model": dr["model"], "fail_day": dr["fail_day"],
                      "mon": mon.to_numpy(), "eval": ev.to_numpy(), "trainh": dr.index.isin(trh), "cal": dr.index.isin(cal),
                      "fail": (~healthy).to_numpy()})
    return s, models


def main(full=False):
    global OUT, NB
    if full:                      # every monitored drive (for the fleet-level alarm policy)
        OUT, NB = os.path.join(ROOT, "data", "store_all"), 16
    os.makedirs(OUT, exist_ok=True)
    s, models = drive_sets()
    s.to_parquet(os.path.join(OUT, "sets.parquet"), index=False)
    keep = s[s[["mon", "eval", "trainh", "cal", "fail"] if full else ["eval", "trainh", "cal", "fail"]].any(axis=1)]
    print("drives: eval", int(s["eval"].sum()), "of which failed", int((s["eval"] & s["fail"]).sum()),
          "trainh", int(s["trainh"].sum()), "cal", int(s["cal"].sum()), "fail", int(s["fail"].sum()),
          "union", len(keep), flush=True)
    dr = pd.read_parquet(os.path.join(D, "drives.parquet"), columns=["code", "drive_id"])
    code_of = pd.Series(dr["code"].to_numpy(), index=dr["drive_id"])
    want = pd.Index(dr.set_index("code").loc[keep["code"], "drive_id"])
    parts = [[] for _ in range(NB)]
    for y in (2023, 2024, 2025):
        for q in (1, 2, 3, 4):
            f = os.path.join(D, f"Q{q}_{y}.parquet")
            t = pq.read_table(f, columns=["date", "serial_number", "capacity_tb"] + ATTR).to_pandas()
            t = t[t["serial_number"].isin(want)]
            out = pd.DataFrame({"code": code_of.loc[t["serial_number"]].to_numpy().astype(np.int32),
                                "day": t["date"].values.astype("datetime64[D]").astype(np.int32)})
            out["capacity_tb"] = t["capacity_tb"].to_numpy(np.float32)
            for a in ATTR:
                out[a] = t[a].to_numpy(np.float32)
            for k in range(NB):          # spill to disk to bound memory
                fn = os.path.join(OUT, f"tmp_{k}_{y}{q}.parquet")
                out[out["code"] % NB == k].to_parquet(fn, index=False)
                parts[k].append(fn)
            print(f"Q{q}_{y}", len(out), flush=True)
            del t, out
    for k in range(NB):
        b = pd.concat([pd.read_parquet(fn) for fn in parts[k]], ignore_index=True).sort_values(["code", "day"])
        for fn in parts[k]:
            os.remove(fn)
        b = b.drop_duplicates(["code", "day"])
        pq.write_table(pa.Table.from_pandas(b, preserve_index=False), os.path.join(OUT, f"bucket_{k}.parquet"),
                       compression="zstd")
        print("bucket", k, len(b), flush=True)
        parts[k] = None


if __name__ == "__main__":
    main(full="--all" in sys.argv)
