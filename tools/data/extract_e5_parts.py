"""Probe and selectively extract E5 bin parts from downloaded zips.

E5 parts are ``ta1-<os>-<host>-e5-<variant>.bin.N.gz`` members inside
Google-Drive zip downloads. This tool reads the first timestamp of every
part directly from the zip (no full extraction), maps each part to a May
2019 day, and extracts only the parts whose day is in the requested set.
This keeps disk usage bounded to the ORTHRUS protocol days.

Usage:
  python tools/data/extract_e5_parts.py \
      --raw data/raw/theia_e5 --out data/raw/theia_e5_parts \
      --days 8,9,10,11,12,13,14,15
"""
from __future__ import annotations

import argparse
import calendar
import gzip
import glob
import os
import re
import zipfile
from datetime import datetime
from pathlib import Path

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
    ap.add_argument("--raw", required=True, help="dir with *.zip downloads")
    ap.add_argument("--out", required=True, help="dir to extract parts into")
    ap.add_argument("--days", required=True,
                    help="comma-separated May days to extract")
    ap.add_argument("--probe-only", action="store_true",
                    help="only print the day mapping, do not extract")
    args = ap.parse_args()

    days = set(int(x) for x in args.days.split(","))
    lo = utc_ns(2019, 5, 8)
    hi = utc_ns(2019, 5, 18)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    by_day: dict[int, list[str]] = {}
    n_extract = n_skip = n_missing_ts = 0
    for z in sorted(glob.glob(str(Path(args.raw) / "*.zip"))):
        zf = zipfile.ZipFile(z)
        for name in zf.namelist():
            if not re.search(r"\.bin(\.\d+)?\.gz$", name):
                continue
            try:
                with zf.open(name) as raw, gzip.GzipFile(fileobj=raw) as fh:
                    ts = None
                    for rec in fastavro.reader(fh, handle_unicode_errors="replace"):
                        ts = first_ts(rec)
                        if ts is not None:
                            break
            except Exception as exc:  # noqa: BLE001 - probe must not die on one part
                print(f"[probe] FAIL {name}: {exc}", flush=True)
                continue
            if ts is None:
                n_missing_ts += 1
                print(f"[probe] no-ts {name}", flush=True)
                continue
            day = (ts - lo) // 86_400_000_000_000 + 8
            if not (lo <= ts < hi):
                day = -1
            by_day.setdefault(day, []).append(name)
            if day in days:
                dest = out / os.path.basename(name)
                if dest.exists() and dest.stat().st_size == zf.getinfo(name).file_size:
                    n_skip += 1
                    continue
                if args.probe_only:
                    continue
                with zf.open(name) as src, open(dest, "wb") as dst:
                    while True:
                        chunk = src.read(1 << 20)
                        if not chunk:
                            break
                        dst.write(chunk)
                n_extract += 1
        print(f"[extract] {os.path.basename(z)} done "
              f"(extracted={n_extract} skipped={n_skip})", flush=True)

    print(f"[extract] summary: extracted={n_extract} skipped={n_skip} "
          f"no-ts={n_missing_ts}")
    for day in sorted(by_day):
        if day >= 8 and day <= 17:
            files = by_day[day]
            print(f"  May {day}: {len(files)} parts "
                  f"({'selected' if day in days else 'not selected'})")
            if day in days:
                for f in files[:8]:
                    print(f"    {f}")
                if len(files) > 8:
                    print(f"    ... +{len(files) - 8} more")


if __name__ == "__main__":
    main()
