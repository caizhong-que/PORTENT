"""Drop exact-duplicate rows from an 8-column edge CSV (streaming).

The E3 converter merges overlapping official archives without
deduplication: ~57% of CADETS rows and ~30% of CLEARSCOPE rows are exact
duplicates of an earlier row (same actor, object, action, timestamp).
This script writes a deduplicated copy (first occurrence wins) and
reports duplicate statistics. It never edits the input in place.

Usage:
  python tools/data/dedup_csv.py --in data/processed/cadets_e3/cadets_train.csv.gz
      --out data/processed/cadets_e3_dedup/cadets_train.csv.gz
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import heapq
import os
import shutil
import tempfile
from pathlib import Path


def _row_hash(row: list[str]) -> int:
    h = hashlib.blake2b(digest_size=16)
    h.update(b"|")
    for field in row:
        h.update(field.encode("utf-8", errors="replace"))
        h.update(b"\x1f")
    return int.from_bytes(h.digest(), "big")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="src", required=True)
    ap.add_argument("--out", dest="dst", required=True)
    ap.add_argument("--exact", action="store_true",
                    help="store full row tuples (more RAM) instead of "
                         "128-bit content hashes (negligible collision risk)")
    ap.add_argument("--partitions", type=int, default=0,
                    help="dedup in N hash partitions (memory /N, then merge; "
                         "use for files whose unique-row set exceeds RAM)")
    args = ap.parse_args()

    Path(args.dst).parent.mkdir(parents=True, exist_ok=True)
    if args.partitions > 1:
        _partition_dedup(args.src, args.dst, args.partitions)
        return
    seen: set = set()
    n_in = n_out = 0
    with gzip.open(args.src, "rt", encoding="utf-8", errors="replace",
                   newline="") as fh, gzip.open(args.dst, "wt",
                                                encoding="utf-8",
                                                newline="") as out:
        r = csv.reader(fh)
        w = csv.writer(out)
        header = next(r, None)
        if header:
            w.writerow(header)
        for row in r:
            if len(row) < 6:
                continue
            n_in += 1
            if args.exact:
                key = tuple(row)
            else:
                key = _row_hash(row)
            if key in seen:
                continue
            seen.add(key)
            w.writerow(row)
            n_out += 1
    print(f"[dedup] {args.src}: in={n_in:,} out={n_out:,} "
          f"dropped={n_in - n_out:,} ({100 * (n_in - n_out) / max(1, n_in):.1f}%)")


def _partition_dedup(src: str, dst: str, P: int) -> None:
    """Exact, order-preserving dedup with bounded memory.

    Identical rows share a hash, so every duplicate lands in the same
    partition. Pass k keeps rows with hash % P == k (first occurrence wins)
    and writes a partition file; the final k-way merge restores the global
    timestamp order.
    """
    tmpdir = tempfile.mkdtemp(prefix="dedup_part_")
    n_in = n_out = 0
    header_row = None
    try:
        part_paths = []
        for k in range(P):
            part = os.path.join(tmpdir, f"part_{k}.csv.gz")
            seen: set = set()
            with gzip.open(src, "rt", encoding="utf-8", errors="replace",
                           newline="") as fh, gzip.open(
                part, "wt", encoding="utf-8", newline=""
            ) as out:
                w = csv.writer(out)
                r = csv.reader(fh)
                header = next(r, None)
                if header:
                    if header_row is None:
                        header_row = header
                    w.writerow(header)
                for row in r:
                    if len(row) < 6:
                        continue
                    n_in += 1
                    hkey = _row_hash(row)
                    if hkey % P != k:
                        continue
                    if hkey in seen:
                        continue
                    seen.add(hkey)
                    w.writerow(row)
            print(f"[dedup] partition {k}/{P}: unique_in_partition={len(seen):,}",
                  flush=True)
            part_paths.append(part)
            del seen

        def open_part(p):
            f = gzip.open(p, "rt", encoding="utf-8", errors="replace",
                          newline="")
            next(f, None)  # skip header
            return f

        def line_key(line):
            return int(line.split(",", 6)[5])

        streams = [open_part(p) for p in part_paths]
        try:
            with gzip.open(dst, "wt", encoding="utf-8", newline="") as out:
                w = csv.writer(out)
                w.writerow(header_row or [])
                for line in heapq.merge(*streams, key=line_key):
                    w.writerow(line.rstrip("\n").split(","))
                    n_out += 1
        finally:
            for s in streams:
                s.close()
        print(f"[dedup] {src}: in={n_in:,} out={n_out:,} "
              f"dropped={n_in - n_out:,} "
              f"({100 * (n_in - n_out) / max(1, n_in):.1f}%)")
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


if __name__ == "__main__":
    main()
