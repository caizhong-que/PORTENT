"""PIDSMaker-style edge-type normalization for the 8-column edge CSV.

Normalization policy (mirrors PIDSMaker's darpa_tc preprocessing):
  1. Drop excluded edge types (EVENT_FCNTL, EVENT_OTHER,
     EVENT_ADD_OBJECT_ATTRIBUTE, EVENT_FLOWS_TO);
  2. Optionally keep only the 10 DARPA-TC edge types used by PIDSMaker
     (CONNECT, EXECUTE, OPEN, READ, RECVFROM, RECVMSG, SENDMSG, SENDTO,
     WRITE, CLONE);
  3. Reverse the semantic direction for read-like/execute/open edges so
     edges share one convention (actor/object swapped).

Usage:
  python tools/data/normalize_edges.py --in X.csv.gz --out Y.csv.gz
      [--keep10] [--no-reverse]
"""
from __future__ import annotations

import argparse
import csv
import gzip
from pathlib import Path


EXCLUDE = {
    "EVENT_FCNTL",
    "EVENT_OTHER",
    "EVENT_ADD_OBJECT_ATTRIBUTE",
    "EVENT_FLOWS_TO",
}

KEEP10 = {
    "EVENT_CONNECT",
    "EVENT_EXECUTE",
    "EVENT_OPEN",
    "EVENT_READ",
    "EVENT_RECVFROM",
    "EVENT_RECVMSG",
    "EVENT_SENDMSG",
    "EVENT_SENDTO",
    "EVENT_WRITE",
    "EVENT_CLONE",
}

REVERSE = {
    "EVENT_EXECUTE",
    "EVENT_LSEEK",
    "EVENT_MMAP",
    "EVENT_OPEN",
    "EVENT_ACCEPT",
    "EVENT_READ",
    "EVENT_RECVFROM",
    "EVENT_RECVMSG",
    "EVENT_READ_SOCKET_PARAMS",
    "EVENT_CHECK_FILE_ATTRIBUTES",
    "READ",
}


def normalize_row(row: list[str], keep10: bool, reverse: bool):
    action = row[4].upper()
    if action in EXCLUDE:
        return None
    if keep10 and action not in KEEP10:
        return None
    out = list(row)
    if reverse and action in REVERSE:
        out[0], out[2] = row[2], row[0]
        out[1], out[3] = row[3], row[1]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="src", required=True)
    ap.add_argument("--out", dest="dst", required=True)
    ap.add_argument("--keep10", action="store_true",
                    help="keep only the 10 DARPA-TC edge types")
    ap.add_argument("--no-reverse", action="store_true",
                    help="do not reverse read-like edge directions")
    args = ap.parse_args()

    Path(args.dst).parent.mkdir(parents=True, exist_ok=True)
    n_in = n_out = n_excl = 0
    stats: dict[str, int] = {}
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
            action = row[4].upper()
            stats[action] = stats.get(action, 0) + 1
            norm = normalize_row(row, args.keep10, not args.no_reverse)
            if norm is None:
                n_excl += 1
                continue
            w.writerow(norm)
            n_out += 1
    print(f"[normalize] in={n_in:,} out={n_out:,} "
          f"dropped={n_excl:,} ({100 * n_excl / max(1, n_in):.1f}%)")
    kept = sorted((k, v) for k, v in stats.items()
                  if v and k not in EXCLUDE and (not args.keep10
                                                 or k in KEEP10))
    print("[normalize] kept actions:", ", ".join(
        f"{k}({v * 100 / max(1, n_in):.1f}%)" for k, v in kept[:14]))


if __name__ == "__main__":
    main()
