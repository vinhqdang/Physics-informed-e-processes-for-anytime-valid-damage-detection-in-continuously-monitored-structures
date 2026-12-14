"""Per-drive event tables from quarterly (or yearly) parquet files, memory-lean (numpy).

For every drive: model, capacity, first and last reported date, number of reported days, recorded
failure date, and the days on which a raw counter increased, with the observed-day index t (count of
reported days since the drive's first report in the study window) and the increments. A missing value
is skipped: the next reported value is compared with the last non-missing one (carried across files).

Usage:
  python build_events.py                      # Backblaze, data/derived/Q*_20*.parquet
  python build_events.py alibaba              # Alibaba SSD, data/alibaba/derived/20*.parquet
Outputs (same folder): drives.parquet, events.parquet.
"""
import glob
import os
import sys

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.parquet as pq

HERE = os.path.dirname(os.path.abspath(__file__))

FLEETS = {
    "backblaze": dict(
        folder=os.path.join(HERE, "..", "data", "derived"), pattern="Q*_20*.parquet",
        id="serial_number", date="date", model="model", capacity="capacity_tb", failure="failure",
        counters=[f"smart_{k}_raw" for k in (5, 187, 188, 197, 198, 199)], chunk_rg=None),
    "alibaba": dict(
        folder=os.path.join(HERE, "..", "data", "alibaba", "derived"), pattern="20*.parquet",
        id="disk_id", date="ds", model="model", capacity=None, failure=None,
        # counters whose daily increment rate is >10x higher on drives that later fail (2018 sample)
        counters=[f"r_{k}" for k in (5, 170, 181, 182, 183, 184, 187, 197, 198, 199)], chunk_rg=30,
        id_with_model=True),
}


def file_key(p):
    b = os.path.basename(p).replace(".parquet", "")
    if b.startswith("Q"):
        q, y = b.split("_")
        return (int(y), int(q[1]))
    return (int(b), 0)


class Registry:
    """Maps drive identifiers to consecutive integer codes and holds per-drive carried state."""

    def __init__(self, n_cnt):
        self.index = pd.Index([])
        self.n_cnt = n_cnt
        self.last_val = np.zeros((0, n_cnt), dtype=np.float64)
        self.last_t = np.zeros(0, dtype=np.int64)

    def codes(self, ids):
        uniq = pd.unique(ids)
        new = pd.Index(uniq).difference(self.index)
        if len(new):
            self.index = self.index.append(new)
            k = len(new)
            self.last_val = np.vstack([self.last_val, np.full((k, self.n_cnt), np.nan)])
            self.last_t = np.concatenate([self.last_t, np.full(k, -1, dtype=np.int64)])
        return self.index.get_indexer(ids)


def to_days(col):
    """Days since 1970-01-01 as int32, from datetime, 'YYYY-MM-DD' or 'YYYYMMDD' values."""
    if pd.api.types.is_datetime64_any_dtype(col):
        return col.values.astype("datetime64[D]").astype(np.int64).astype(np.int32)
    u, inv = np.unique(col.astype(str).values, return_inverse=True)
    du = pd.to_datetime(pd.Series(u), format="mixed").values.astype("datetime64[D]").astype(np.int64)
    return du[inv].astype(np.int32)


def process(fleet):
    cfg = FLEETS[fleet]
    files = sorted(glob.glob(os.path.join(cfg["folder"], cfg["pattern"])), key=file_key)
    cnt = cfg["counters"]
    reg = Registry(len(cnt))
    ev_parts, sum_parts = [], []
    chunks = []
    for f in files:
        nrg = pq.ParquetFile(f).num_row_groups
        step = cfg["chunk_rg"] or nrg
        chunks += [(f, list(range(a, min(a + step, nrg)))) for a in range(0, nrg, step)]
    for f, rgs in chunks:
        cols = [cfg["id"], cfg["date"], cfg["model"]] + cnt
        if cfg["capacity"]:
            cols.append(cfg["capacity"])
        if cfg["failure"]:
            cols.append(cfg["failure"])
        pf = pq.ParquetFile(f)
        avail = set(pf.schema_arrow.names)
        tab = pf.read_row_groups(rgs, columns=[c for c in cols if c in avail])
        model = pd.Categorical(tab.column(cfg["model"]).to_pandas())
        ids = tab.column(cfg["id"]).to_numpy()
        if cfg.get("id_with_model"):           # Alibaba: disk_id is unique only within a model
            ids = pd.Series(np.asarray(model.astype(str))).str.cat(pd.Series(ids).astype(str), sep=":").values
        code = reg.codes(ids).astype(np.int64)
        day = to_days(tab.column(cfg["date"]).to_pandas())
        order = np.lexsort((day, code))
        code, day = code[order], day[order]
        mcode = model.codes[order]
        n = code.size
        start = np.ones(n, dtype=bool)
        start[1:] = code[1:] != code[:-1]
        sidx = np.flatnonzero(start)
        grp = np.cumsum(start) - 1
        rank = np.arange(n) - sidx[grp]
        gcode = code[sidx]
        t = reg.last_t[code] + rank + 1
        ar = np.arange(n)
        incs = np.zeros((n, len(cnt)), dtype=np.float32)
        end_idx = np.r_[sidx[1:], n] - 1
        for j, c in enumerate(cnt):
            if c in avail:
                v = tab.column(c).to_numpy(zero_copy_only=False).astype(np.float64)[order]
            else:
                v = np.full(n, np.nan)
            carry = reg.last_val[gcode, j]
            v2 = v.copy()
            fill_start = start & np.isnan(v2)
            v2[fill_start] = carry[grp[fill_start]]
            idx = np.where(~np.isnan(v2) | start, ar, 0)
            np.maximum.accumulate(idx, out=idx)
            filled = v2[idx]
            prev = np.empty(n)
            prev[0] = np.nan
            prev[1:] = filled[:-1]
            prev[start] = carry
            d = v - prev
            d = np.where(np.isnan(d) | (d < 0), 0.0, d)
            incs[:, j] = d
            lastv = filled[end_idx]
            ok = ~np.isnan(lastv)
            reg.last_val[gcode[ok], j] = lastv[ok]
            del v, v2, idx, filled, prev, d
        reg.last_t[gcode] = t[end_idx]
        any_inc = (incs > 0).any(axis=1)
        ev = pd.DataFrame({"code": code[any_inc], "day": day[any_inc], "t": t[any_inc]})
        for j, c in enumerate(cnt):
            ev[c] = incs[any_inc, j]
        ev_parts.append(ev)
        s = pd.DataFrame({
            "code": gcode,
            "model": np.asarray(model.categories)[mcode[end_idx]],
            "first": day[sidx], "last": day[end_idx],
            "n_days": np.diff(np.r_[sidx, n]),
            "year": file_key(f)[0]})
        if cfg["capacity"] and cfg["capacity"] in avail:
            cap = tab.column(cfg["capacity"]).to_numpy(zero_copy_only=False).astype(np.float64)[order]
            s["capacity"] = np.fmax.reduceat(cap, sidx)
        if cfg["failure"] and cfg["failure"] in avail:
            fl = tab.column(cfg["failure"]).to_numpy(zero_copy_only=False).astype(np.int8)[order]
            fmax = np.maximum.reduceat(fl, sidx)
            fday = np.where(fl == 1, day, -1)
            s["failure"] = fmax
            s["fail_day"] = np.maximum.reduceat(fday, sidx)
        sum_parts.append(s)
        print(os.path.basename(f), rgs[0], "rows", n, "events", int(any_inc.sum()), "drives", len(reg.index),
              flush=True)
        del tab, incs, ids, code, day, order, t
    allq = pd.concat(sum_parts, ignore_index=True)
    g = allq.groupby("code")
    agg = {"model": ("model", "last"), "first": ("first", "min"), "last": ("last", "max"),
           "n_days": ("n_days", "sum")}
    if "capacity" in allq:
        agg["capacity"] = ("capacity", "max")
    if "failure" in allq:
        agg["failure"] = ("failure", "max")
        agg["fail_day"] = ("fail_day", "max")
    dr = g.agg(**agg)
    nd = allq.pivot_table(index="code", columns="year", values="n_days", aggfunc="sum")
    for y in nd.columns:
        dr[f"n_days_{y}"] = nd[y].reindex(dr.index).fillna(0).astype(np.int32)
    dr.insert(0, "drive_id", np.asarray(reg.index)[dr.index.values])
    dr = dr.reset_index()
    ev = pd.concat(ev_parts, ignore_index=True)
    dr.to_parquet(os.path.join(cfg["folder"], "drives.parquet"), index=False)
    ev.to_parquet(os.path.join(cfg["folder"], "events.parquet"), index=False)
    msg = f"drives {len(dr)} events {len(ev)}"
    if "failure" in dr:
        msg += f" failed {int(dr['failure'].sum())}"
    print(msg)


if __name__ == "__main__":
    process(sys.argv[1] if len(sys.argv) > 1 else "backblaze")
