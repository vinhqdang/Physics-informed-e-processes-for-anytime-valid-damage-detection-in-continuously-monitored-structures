"""Download Backblaze Drive Stats quarters and keep the columns used in the study.

Raw ZIPs are downloaded to a temporary folder, read day by day and deleted; only a compact
parquet file per quarter is kept (data/derived/, not redistributed). Source: Backblaze Drive Stats,
https://www.backblaze.com/cloud-storage/resources/hard-drive-test-data (cite Backblaze as the source).

Usage: python fetch_backblaze.py Q1_2023 Q2_2023 ...   (default: 2023 Q1 - 2025 Q4)
"""
import io
import os
import subprocess
import sys
import zipfile

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "data", "derived")
TMP = os.environ.get("BB_TMP", os.path.join(HERE, "..", "data", "tmp"))
URL = "https://f001.backblazeb2.com/file/Backblaze-Hard-Drive-Data/data_{q}.zip"
SMART = [5, 9, 187, 188, 194, 197, 198, 199]
COLS = ["date", "serial_number", "model", "capacity_bytes", "failure"] + [f"smart_{k}_raw" for k in SMART]
SCHEMA = pa.schema([("date", pa.date32()), ("serial_number", pa.string()), ("model", pa.string()),
                    ("capacity_tb", pa.float32()), ("failure", pa.int8())]
                   + [(f"smart_{k}_raw", pa.float64()) for k in SMART])


def quarters_default():
    return [f"Q{i}_{y}" for y in (2023, 2024, 2025) for i in (1, 2, 3, 4)]


def read_day(fh):
    df = pd.read_csv(fh, usecols=lambda c: c in COLS, low_memory=False)
    for c in COLS:
        if c not in df.columns:
            df[c] = np.nan
    out = pd.DataFrame({
        "date": pd.to_datetime(df["date"]).dt.date,
        "serial_number": df["serial_number"].astype(str),
        "model": df["model"].astype(str).str.strip(),
        "capacity_tb": (pd.to_numeric(df["capacity_bytes"], errors="coerce") / 1e12).astype("float32"),
        "failure": pd.to_numeric(df["failure"], errors="coerce").fillna(0).astype("int8"),
    })
    for k in SMART:
        out[f"smart_{k}_raw"] = pd.to_numeric(df[f"smart_{k}_raw"], errors="coerce").astype("float64")
    return out


def fetch(q):
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(TMP, exist_ok=True)
    dst = os.path.join(OUT, f"{q}.parquet")
    if os.path.exists(dst):
        print(q, "exists", flush=True)
        return
    zpath = os.path.join(TMP, f"data_{q}.zip")
    subprocess.run(["curl", "-sS", "--retry", "5", "-o", zpath, URL.format(q=q)], check=True)
    rows = 0
    with zipfile.ZipFile(zpath) as z, pq.ParquetWriter(dst + ".part", SCHEMA, compression="zstd") as w:
        names = sorted(n for n in z.namelist() if n.endswith(".csv") and "__MACOSX" not in n)
        for n in names:
            with z.open(n) as fh:
                df = read_day(io.TextIOWrapper(fh, encoding="utf-8", errors="replace"))
            w.write_table(pa.Table.from_pandas(df, schema=SCHEMA, preserve_index=False))
            rows += len(df)
    os.replace(dst + ".part", dst)
    os.remove(zpath)
    print(q, "days", len(names), "rows", rows, flush=True)


if __name__ == "__main__":
    for q in (sys.argv[1:] or quarters_default()):
        fetch(q)
