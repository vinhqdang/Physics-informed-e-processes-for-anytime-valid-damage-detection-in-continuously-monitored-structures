"""Convert the Alibaba SSD daily SMART logs (Tianchi dataset 95044, CC BY-NC-SA 4.0) to parquet.

The two archives smartlog2018ssd.zip and smartlog2019ssd.zip must be downloaded manually from
Tianchi (login required) into data/alibaba/. Daily CSVs are read directly from the archives
(no extraction); only identifiers and selected raw counters are kept.
Output: data/alibaba/derived/{year}.parquet. Raw data are not redistributed.
"""
import os
import sys
import zipfile

import pyarrow as pa
import pyarrow.csv as pcsv
import pyarrow.parquet as pq

HERE = os.path.dirname(os.path.abspath(__file__))
A = os.path.join(HERE, "..", "data", "alibaba")
RAW = [5, 9, 12, 170, 171, 172, 173, 174, 177, 180, 181, 182, 183, 184, 187, 188, 194, 195,
       197, 198, 199, 233, 241, 242]
KEEP = ["disk_id", "ds", "model"] + [f"r_{k}" for k in RAW]


def convert(year):
    zpath = os.path.join(A, f"smartlog{year}ssd.zip")
    out = os.path.join(A, "derived")
    os.makedirs(out, exist_ok=True)
    z = zipfile.ZipFile(zpath)
    names = sorted(n for n in z.namelist() if n.endswith(".csv"))
    types = {"disk_id": pa.int64(), "ds": pa.string(), "model": pa.string()}
    types.update({c: pa.float64() for c in KEEP[3:]})
    schema = pa.schema([(c, types[c]) for c in KEEP])
    w = pq.ParquetWriter(os.path.join(out, f"{year}.parquet"), schema, compression="zstd")
    rows = 0
    for n in names:
        with z.open(n) as h:
            t = pcsv.read_csv(h, convert_options=pcsv.ConvertOptions(
                include_columns=KEEP, include_missing_columns=True, column_types=types,
                null_values=["", "\\N", "NULL", "NaN", "nan"], strings_can_be_null=True))
        t = t.select(KEEP).cast(schema)
        w.write_table(t)
        rows += t.num_rows
    w.close()
    print(year, "files", len(names), "rows", rows, flush=True)


if __name__ == "__main__":
    for y in (sys.argv[1:] or ["2018", "2019"]):
        convert(int(y))
