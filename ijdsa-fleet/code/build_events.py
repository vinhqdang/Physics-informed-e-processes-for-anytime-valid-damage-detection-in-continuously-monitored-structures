"""Per-drive event tables from the quarterly parquet files.

For every drive: model, capacity, first and last reported date, number of reported days, recorded
failure date (Backblaze `failure` = 1 on the last day), and the list of days on which a SMART raw
counter increased (counters 5, 187, 188, 197, 198, 199), with the observed-day index t (count of
reported days since the drive's first report in the study window) and the increments.

Outputs (data/derived/): drives.parquet, events.parquet.
"""
import glob
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(HERE, "..", "data", "derived")
CNT = [5, 187, 188, 197, 198, 199]
COLS = [f"smart_{k}_raw" for k in CNT]


def qkey(p):
    q, y = os.path.basename(p).replace(".parquet", "").split("_")
    return (int(y), int(q[1]))


def main():
    files = sorted((f for f in glob.glob(os.path.join(D, "Q*_20*.parquet"))), key=qkey)
    last = pd.DataFrame({c: pd.Series(dtype="float64") for c in COLS + ["t"]})
    sum_parts = []
    ev_parts = []
    for f in files:
        df = pd.read_parquet(f, columns=["date", "serial_number", "model", "capacity_tb", "failure"] + COLS)
        df = df.sort_values(["serial_number", "date"], kind="mergesort").reset_index(drop=True)
        # observed-day index continuing from previous quarters
        t0 = df["serial_number"].map(last["t"]).fillna(-1).astype(np.int64)
        df["t"] = t0 + df.groupby("serial_number").cumcount() + 1
        # increments, using the last value of the previous quarter for the first row of each drive
        first = ~df["serial_number"].duplicated()
        inc = {}
        for c in COLS:
            pv = df.groupby("serial_number")[c].shift(1).to_numpy(dtype="float64", copy=True)
            fm = first.to_numpy()
            pv[fm] = df.loc[fm, "serial_number"].map(last[c]).to_numpy(dtype="float64")
            prev = pd.Series(pv, index=df.index)
            # carry forward missing values: compare with the last non-missing value
            prev = prev.groupby(df["serial_number"]).ffill() if prev.isna().any() else prev
            d = (df[c] - prev).clip(lower=0)
            inc[c] = d.fillna(0.0)
        incdf = pd.DataFrame(inc)
        any_inc = (incdf > 0).any(axis=1)
        ev = pd.concat([df.loc[any_inc, ["serial_number", "date", "t"]], incdf[any_inc]], axis=1)
        ev_parts.append(ev)
        # drive summary
        g = df.groupby("serial_number")
        s = pd.DataFrame({"model": g["model"].last(), "capacity_tb": g["capacity_tb"].max(),
                          "first": g["date"].min(), "last": g["date"].max(), "n_days": g.size(),
                          "failure": g["failure"].max()})
        s["year"] = qkey(f)[0]
        fd = df.loc[df["failure"] == 1].groupby("serial_number")["date"].max()
        s["fail_date"] = fd
        sum_parts.append(s)
        # carry the last observed values (non-missing) and index
        lastq = df.groupby("serial_number")[COLS].last()
        lastq["t"] = g["t"].max()
        last = lastq.astype("float64").combine_first(last)
        print(os.path.basename(f), "rows", len(df), "events", int(any_inc.sum()), flush=True)
    allq = pd.concat(sum_parts)
    g2 = allq.groupby(level=0)
    dr = pd.DataFrame({"model": g2["model"].last(), "capacity_tb": g2["capacity_tb"].max(),
                       "first": g2["first"].min(), "last": g2["last"].max(), "n_days": g2["n_days"].sum(),
                       "failure": g2["failure"].max(), "fail_date": g2["fail_date"].max()})
    nd = allq.rename_axis('serial_number').reset_index().pivot_table(index="serial_number", columns="year", values="n_days", aggfunc="sum")
    for y in nd.columns:
        dr[f"n_days_{y}"] = nd[y].reindex(dr.index).fillna(0).astype(int)
    dr.index.name = "serial_number"
    dr.reset_index().to_parquet(os.path.join(D, "drives.parquet"), index=False)
    pd.concat(ev_parts).to_parquet(os.path.join(D, "events.parquet"), index=False)
    print("drives", len(dr), "failed", int(dr["failure"].sum()))


if __name__ == "__main__":
    main()
