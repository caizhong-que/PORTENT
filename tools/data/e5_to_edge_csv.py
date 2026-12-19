"""Stream DARPA E5 .bin (Avro OCF, CDM v20) parts -> 8-column edge CSV.

E5 raw files are ``ta1-<os>-e5-official*.bin.NNN.gz``: gzip-compressed Avro
Object Container Files whose records are ``com.bbn.tc.schema.avro.cdm20.
TCCDMDatum`` (the same CDM v20 model as the E3 JSON, in Avro binary). This
script streams each part with ``fastavro`` and writes the 8-column format
the FLASH-RT pipeline consumes, with real-time day filters.

Usage:
  python tools/data/e5_to_edge_csv.py --raw data/raw/cadets_e5/cadets \
      --outdir data/processed/cadets_e5 \
      --gt baselines/orthrus/Ground_Truth/darpa/darpa/E5-CADETS
"""
from __future__ import annotations

import argparse
import calendar
import csv
import gzip
import glob
import heapq
import json
import multiprocessing
import os
import tempfile
import uuid
from datetime import datetime
from pathlib import Path

import fastavro


CSV_HEADER = ["actorID", "actor_type", "objectID", "object_type",
              "action", "timestamp", "exec", "path"]


def utc_ns(y, m, d, hh=0, mm=0, ss=0) -> int:
    return int(calendar.timegm(datetime(y, m, d, hh, mm, ss).timetuple())) * 10**9


# ORTHRUS E5 protocols (baselines/orthrus/src/config.py):
#   CADETS_E5   : train graph_8/9/11, test graph_16/17; attacks on
#                 May 16 09:31--10:12 and May 17 10:15--15:33.
#   THEIA_E5    : train graph_8/9/10, test graph_14/15; attack on
#                 May 15 14:47--15:08.
#   CLEARSCOPE_E5: train graph_8/9, test graph_14/15/17; attacks on
#                 May 15 and May 17.
# We train on all pre-test benign days and test on the ORTHRUS test days.
DATASET_DAYS = {
    "cadets": {"benign": [8, 9, 10, 11, 12, 13, 14, 15], "test": [16, 17]},
    "theia": {"benign": [8, 9, 10, 11, 12, 13], "test": [14, 15]},
    "clearscope": {"benign": [8, 9, 10, 11, 12, 13], "test": [14, 15, 17]},
}


def _b(uid):
    if uid is None:
        return None
    if isinstance(uid, dict):
        uid = uid.get("uuid", uid.get("UUID", ""))
    if isinstance(uid, bytes):
        if len(uid) == 16:
            try:
                # CDM v20 stores UUIDs as 16 raw bytes; canonicalize to
                # the dash-uppercase form used by the ORTHRUS GT files.
                return str(uuid.UUID(bytes=uid)).upper()
            except ValueError:
                pass
        return uid.decode("utf-8", errors="replace").strip().upper()
    return str(uid).strip().upper()


def iter_parts(raw: Path):
    for pattern in ("**/*.bin.*.gz", "**/*.bin.gz"):
        for p in sorted(glob.glob(str(raw / pattern), recursive=True)):
            if p.endswith(".part") or ".part" in os.path.basename(p):
                continue
            yield Path(p)


def iter_records(part: Path):
    with gzip.open(part, "rb") as fh:
        # THEIA E5 contains a small number of fields with invalid UTF-8
        # bytes; replace them instead of failing the whole part.
        for rec in fastavro.reader(fh, handle_unicode_errors="replace"):
            yield rec


def build_index_and_timing(raw: Path, gt: set, index_path: Path):
    types: dict[str, str] = {}
    gt_times: list[int] = []
    n_rec = n_ev = 0
    for part in iter_parts(raw):
        part_start = n_rec
        for rec in iter_records(part):
            n_rec += 1
            d = rec.get("datum", rec)
            if not isinstance(d, dict):
                continue
            uid = _b(d.get("uuid"))
            ts = d.get("timestampNanos")
            if isinstance(ts, dict):
                ts = ts.get("long", ts.get("int", 0))
            if ts:
                n_ev += 1
                ts = int(ts or 0)
                subj = _b(d.get("subject"))
                po = _b(d.get("predicateObject"))
                if (subj and subj in gt) or (po and po in gt):
                    gt_times.append(ts)
            elif uid:
                types[uid] = str(d.get("type") or "ENTITY")
        print(f"[index] {os.path.basename(part)} done: "
              f"{n_rec - part_start:,} records, {len(types):,} entities",
              flush=True)
    index_path.parent.mkdir(parents=True, exist_ok=True)
    index_path.write_text(json.dumps(types), encoding="utf-8")
    print(f"[index] {len(types):,} entities, {n_ev:,} events, "
          f"{n_rec:,} records -> {index_path}", flush=True)
    return types, gt_times


def day_bounds(day: int) -> tuple[int, int]:
    return utc_ns(2019, 5, day), utc_ns(2019, 5, day + 1)


def _iter_rows(part):
    """Yield (ts, subj, po, action) for every usable record of one part."""
    for rec in iter_records(part):
        d = rec.get("datum", rec)
        if not isinstance(d, dict):
            continue
        ts = d.get("timestampNanos")
        if isinstance(ts, dict):
            ts = ts.get("long", ts.get("int", 0))
        if not ts:
            continue
        ts = int(ts)
        subj = _b(d.get("subject"))
        po = _b(d.get("predicateObject"))
        if not subj or not po:
            continue
        yield ts, subj, po, str(d.get("type", "<UNK>"))


def _chunk_part(args):
    """Worker: convert one part to a 4-column timestamp-ordered chunk."""
    idx, part, tmpdir = args
    out = os.path.join(tmpdir, f"chunk_{idx:04d}.csv.gz")
    n = 0
    with gzip.open(out, "wt", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        for ts, subj, po, action in _iter_rows(Path(part)):
            w.writerow([subj, po, action, ts])
            n += 1
    return out, n


def convert(types, raw: Path, benign_path: Path, test_path: Path,
            benign_days: list[int], test_days: list[int],
            workers: int = 8):
    """Globally timestamp-ordered conversion (two-phase, parallel).

    E5 parts are per-host/hour and overlap across hosts. Processing them in
    file-name order produces out-of-order CSVs, which breaks the streaming
    windowizer. Phase 1 converts every part to a small chunk in parallel
    (timestamp-ordered within the part); phase 2 k-way merges the chunks by
    timestamp, resolves entity types, and routes each row to the benign or
    test output by day filter.
    """
    benign_segs = [day_bounds(d) for d in benign_days]
    test_segs = [day_bounds(d) for d in test_days]
    parts = sorted(iter_parts(raw))
    tmpdir = tempfile.mkdtemp(prefix="e5_conv_")
    n_b = n_t = 0
    try:
        ctx = multiprocessing.get_context("spawn")
        with ctx.Pool(processes=workers) as pool:
            chunk_results = pool.map(
                _chunk_part,
                [(i, str(p), tmpdir) for i, p in enumerate(parts)],
            )
        n_chunk = sum(n for _, n in chunk_results)
        print(f"[conv] phase1: {len(parts)} parts -> "
              f"{n_chunk:,} chunk rows", flush=True)

        chunk_paths = [c for c, _ in chunk_results]

        def open_chunk(cp):
            return gzip.open(cp, "rt", encoding="utf-8", errors="replace",
                             newline="")

        streams = [open_chunk(cp) for cp in chunk_paths]

        def line_key(line):
            # timestamp is the 4th field of the 4-column chunk
            return int(line.split(",", 3)[3])

        with gzip.open(benign_path, "wt", encoding="utf-8",
                       newline="") as bfh, gzip.open(test_path, "wt",
                                                     encoding="utf-8",
                                                     newline="") as tfh:
            bw = csv.writer(bfh)
            tw = csv.writer(tfh)
            bw.writerow(CSV_HEADER)
            tw.writerow(CSV_HEADER)
            try:
                merged = heapq.merge(*streams, key=line_key)
                for line in merged:
                    subj, po, action, ts = line.rstrip("\n").split(",", 3)
                    ts = int(ts)
                    row = [subj, types.get(subj, "<UNK>"),
                           po, types.get(po, "<UNK>"),
                           action, ts, "", ""]
                    if any(lo <= ts < hi for lo, hi in benign_segs):
                        bw.writerow(row)
                        n_b += 1
                    elif any(lo <= ts < hi for lo, hi in test_segs):
                        tw.writerow(row)
                        n_t += 1
                    if (n_b + n_t) % 20_000_000 == 0:
                        print(f"[conv] merged {n_b + n_t:,} rows "
                              f"(benign={n_b:,} test={n_t:,})", flush=True)
            finally:
                for s in streams:
                    s.close()
        print(f"[conv] phase2: {len(parts)} chunks merged", flush=True)
    finally:
        import shutil
        shutil.rmtree(tmpdir, ignore_errors=True)
    print(f"[conv] benign={n_b:,} test={n_t:,}", flush=True)
    return n_b, n_t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw/cadets_e5/cadets")
    ap.add_argument("--outdir", default="data/processed/cadets_e5")
    ap.add_argument("--dataset", default="cadets",
                    choices=sorted(DATASET_DAYS))
    ap.add_argument("--benign-days", default=None,
                    help="comma-separated May days for benign output")
    ap.add_argument("--test-days", default=None,
                    help="comma-separated May days for test output")
    ap.add_argument("--gt", nargs="*", default=[
        "baselines/orthrus/Ground_Truth/darpa/darpa/E5-CADETS/"
        "node_Nginx_Drakon_APT.csv",
        "baselines/orthrus/Ground_Truth/darpa/darpa/E5-CADETS/"
        "node_Nginx_Drakon_APT_17.csv",
    ])
    ap.add_argument("--index", default=None)
    ap.add_argument("--skip-index", action="store_true",
                    help="load an existing uuid_types JSON instead of "
                         "rescanning every part")
    ap.add_argument("--workers", type=int, default=8,
                    help="parallel workers for phase-1 part conversion")
    args = ap.parse_args()
    raw = Path(args.raw)
    outdir = Path(args.outdir)
    days = DATASET_DAYS[args.dataset]
    benign_days = ([int(x) for x in args.benign_days.split(",")]
                   if args.benign_days else days["benign"])
    test_days = ([int(x) for x in args.test_days.split(",")]
                 if args.test_days else days["test"])
    gt = set()
    for g in args.gt:
        with open(g, encoding="utf-8") as fh:
            for row in csv.reader(fh):
                if row and str(row[0]).strip():
                    gt.add(str(row[0]).strip().upper())
    print(f"[gt] {len(gt)} nodes")
    index_path = Path(args.index or (outdir / f"uuid_types_{args.dataset}_e5.json"))
    if args.skip_index and index_path.exists():
        types = json.loads(index_path.read_text(encoding="utf-8"))
        print(f"[index] loaded {len(types):,} types from {index_path}")
    else:
        types, _ = build_index_and_timing(raw, gt, index_path)
    benign_path = outdir / f"{args.dataset}_e5_benign.csv.gz"
    test_path = outdir / f"{args.dataset}_e5_test.csv.gz"
    convert(types, raw, benign_path, test_path, benign_days, test_days,
            workers=args.workers)


if __name__ == "__main__":
    main()
