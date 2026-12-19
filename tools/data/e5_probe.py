"""Probe E5 CADETS bin parts: first-timestamp per part (zip-streamed).

Reads only the first event of each ``ta1-cadets-1-e5-official-2.bin.N.gz``
part inside the downloaded zips (no decompression to disk), then maps
parts to calendar days so the ORTHRUS protocol can select a subset.

Usage:
  python tools/data/e5_probe.py [--out data/raw/cadets_e5/parts_first_ts.json]
"""
from __future__ import annotations

import argparse
import calendar
import glob
import gzip
import json
import re
import zipfile
from datetime import datetime

import fastavro


def utc_ns(y: int, m: int, d: int) -> int:
    return int(calendar.timegm(datetime(y, m, d).timetuple())) * 10**9


def first_ts(rec) -> int | None:
    d = rec.get("datum", rec)
    ts = d.get("timestampNanos")
    if isinstance(ts, dict):
        ts = ts.get("long", ts.get("int", 0))
    return int(ts) if ts else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/raw/cadets_e5/parts_first_ts.json")
    args = ap.parse_args()

    parts: dict[int, int] = {}
    for z in sorted(glob.glob("data/raw/cadets_e5/*.zip")):
        zf = zipfile.ZipFile(z)
        for n in zf.namelist():
            m = re.search(r"\.bin\.(\d+)\.gz$", n)
            if not m:
                continue
            num = int(m.group(1))
            with zf.open(n) as raw, gzip.GzipFile(fileobj=raw) as fh:
                for rec in fastavro.reader(fh):
                    ts = first_ts(rec)
                    if ts is not None:
                        parts[num] = ts
                        break
        print(f"[probe] {z.split('/')[-1]} done ({len(parts)} parts)", flush=True)

    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump({str(k): v for k, v in parts.items()}, fh, indent=1)
    print(f"[probe] {len(parts)} parts -> {args.out}")
    for day in range(8, 18):
        lo, hi = utc_ns(2019, 5, day), utc_ns(2019, 5, day + 1)
        sel = sorted(k for k, v in parts.items() if lo <= v < hi)
        if sel:
            print(f"May {day}: {len(sel)} parts "
                  f"({sel[0]}..{sel[-1]})")


if __name__ == "__main__":
    main()
