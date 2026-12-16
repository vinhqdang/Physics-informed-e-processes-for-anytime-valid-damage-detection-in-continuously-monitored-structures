"""Three example drives for the case-study figure (Fig10): STEP log-wealth and classifier score paths.

A: failed, flagged by both STEP and LEDGER; B: never failed, flagged by STEP but not by LEDGER;
C: failed, flagged by LEDGER more than 60 days ahead but not by STEP. alpha = 0.01. Within each
archetype the drive with the median LEDGER (A, C) or STEP (B) alarm day after the first 60 days of
monitoring is chosen, among drives of models with at least 10,000 drives.
Output: results/case_drives.parquet (code, kind, day, lw, s, floor, fail_day, ledger_day)
"""
import glob
import os
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import baselines_new  # noqa: E402
from exp_main import day  # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
R = os.path.join(ROOT, "results")


def main():
    split = day("2024-01-01")
    sets = pd.read_parquet(os.path.join(ROOT, "data", "store_all", "sets.parquet")).set_index("code")
    la = pd.read_parquet(os.path.join(R, "backblaze_ledger_alarms.parquet")).set_index("code")["ledger@0.01"]
    p = pd.read_parquet(os.path.join(R, "backblaze_ctmt_paths.parquet"))
    thr = np.log(100)
    cross = p[p.lw >= thr].groupby("code").day.min()
    big = sets.model.value_counts()
    df = pd.DataFrame({"fd": sets.fail_day.reindex(la.index), "led": la,
                       "step": cross.reindex(la.index).fillna(-1).astype(int),
                       "model": sets.model.reindex(la.index)})
    df = df[df.model.map(big) >= 10000]
    late = split + 60
    pick = {}
    a = df[(df.fd > 0) & (df.led >= late) & (df.led <= df.fd) & (df.step >= 0) & (df.step <= df.fd)]
    b = df[(df.fd < 0) & (df.step >= late) & (df.led < 0)]
    c = df[(df.fd > 0) & (df.led >= late) & (df.fd - df.led > 60) & (df.step < 0)]
    for k, d, col in (("A", a, "led"), ("B", b, "step"), ("C", c, "led")):
        d = d.sort_values([col, "fd"])
        pick[k] = int(d.index[len(d) // 2])
        print(k, pick[k], d.loc[pick[k]].to_dict(), len(d), flush=True)
    codes = list(pick.values())
    sc = []
    for f in sorted(glob.glob(os.path.join(ROOT, "data", "store_all", "scores_*.parquet"))):
        t = pq.read_table(f, filters=[("code", "in", codes)]).to_pandas()
        sc.append(t)
    sc = pd.concat(sc)
    calmax_q = np.load(os.path.join(ROOT, "data", "store", "calmax_q.npy"))
    qstarts = np.array([day(f"{y}-{m:02d}-01") for y in (2024, 2025) for m in (1, 4, 7, 10)])
    baselines_new.ALPHAS = [0.01]
    fl = np.array([baselines_new.thresholds(calmax_q[q][np.isfinite(calmax_q[q])])[("ltt", 0.01)] for q in range(8)])
    out = []
    for k, cd in pick.items():
        s = sc[sc.code == cd].sort_values("day")
        w = p[p.code == cd].set_index("day").lw
        g = s[["day", "s"]].copy()
        g["lw"] = w.reindex(g.day).to_numpy()
        g["floor"] = fl[np.searchsorted(qstarts, g.day.to_numpy(), side="right") - 1]
        g["code"], g["kind"] = cd, k
        g["fail_day"], g["ledger_day"], g["step_day"] = df.at[cd, "fd"], df.at[cd, "led"], df.at[cd, "step"]
        g["model"] = df.at[cd, "model"]
        out.append(g)
    pd.concat(out).to_parquet(os.path.join(R, "case_drives.parquet"), index=False)


if __name__ == "__main__":
    main()
