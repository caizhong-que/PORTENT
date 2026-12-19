"""Stream raw DARPA E3 CDM chunks -> 8-column compact edge CSV (gzip).

Uses the ORTHRUS CADETS_E3 day boundaries (benign Apr 2-5 + Apr 7-10, test Apr 6/11/12/13) but writes only
the 8 columns the FLASH-RT pipeline consumes (EdgeCsvParser format):

    actorID, actor_type, objectID, object_type, action,
    timestamp(ns), exec, path

This avoids materialising the multi-GB intermediate merged JSONL:
  pass 1 = one index pass over all source chunks (uuid -> type);
  pass 2 = one event pass per output (benign7d / test4d), time-filtered.

Usage:
  python tools/data/raw_to_edge_csv.py --raw data/raw/cadets \
      --outdir D:/flashrt_orthrus --index D:/flashrt_orthrus/uuid_types.json
  # run only a single stage:
  python tools/data/raw_to_edge_csv.py ... --only index|benign7d|test4d
  # quick pipeline validation (stop after N events per output):
  python tools/data/raw_to_edge_csv.py ... --smoke-events 200000
"""
from __future__ import annotations

import argparse
import calendar
import csv
import gzip
import json
import os
from datetime import datetime
from pathlib import Path

from tqdm.auto import tqdm


def utc_ns(y, m, d, hh=0, mm=0, ss=0) -> int:
    return int(calendar.timegm(datetime(y, m, d, hh, mm, ss).timetuple())) * 10**9


D0600 = utc_ns(2018, 4, 6)
D0700 = utc_ns(2018, 4, 7)
D1100 = utc_ns(2018, 4, 11)

# (raw chunk, lo_ns inclusive, hi_ns exclusive); None = unbounded.
BENIGN7D_SEGMENTS = [
    ("ta1-cadets-e3-official.json", None, None),
    ("ta1-cadets-e3-official.json.1", None, None),
    ("ta1-cadets-e3-official.json.2", None, D0600),
    ("ta1-cadets-e3-official-1.json", D0700, None),
    ("ta1-cadets-e3-official-1.json.1", None, None),
    ("ta1-cadets-e3-official-1.json.2", None, None),
    ("ta1-cadets-e3-official-1.json.3", None, D1100),
]
TEST4D_SEGMENTS = [
    ("ta1-cadets-e3-official.json.2", D0600, None),
    ("ta1-cadets-e3-official-1.json.3", D1100, None),
    ("ta1-cadets-e3-official-1.json.4", None, None),
    ("ta1-cadets-e3-official-2.json", None, None),
    ("ta1-cadets-e3-official-2.json.1", None, None),
]

ENTITY_KEYS = (
    "Subject", "FileObject", "NetFlowObject", "SrcSinkObject",
    "UnnamedPipeObject", "MemoryObject", "Principal", "RegistryKeyObject",
)
CSV_HEADER = ["actorID", "actor_type", "objectID", "object_type",
              "action", "timestamp", "exec", "path"]


def _unwrap_uuid(value):
    if isinstance(value, dict):
        return value.get(
            "com.bbn.tc.schema.avro.cdm18.UUID",
            value.get("UUID", value.get("uuid")),
        )
    return value


def _datum(rec: dict) -> dict:
    d = rec.get("datum", rec)
    return d if isinstance(d, dict) else {}


def _manifest_of(segments, raw: Path) -> dict:
    manifest = {}
    for name, _, _ in segments:
        p = raw / name
        st = p.stat()
        manifest[name] = [st.st_size, int(st.st_mtime)]
    return manifest


def build_index(segments, raw: Path, index_path: Path, force: bool = False):
    """Pass 1: uuid -> entity-type map for every source chunk."""
    manifest = _manifest_of(segments, raw)
    if (not force) and index_path.exists():
        try:
            cached = json.loads(index_path.read_text(encoding="utf-8"))
            if cached.get("manifest") == manifest:
                return dict(cached["types"])
        except (OSError, ValueError, KeyError):
            pass

    types: dict[str, str] = {}
    for name, lo, hi in segments:
        p = raw / name
        if not p.exists():
            raise FileNotFoundError(f"missing member part: {p}")
        it = tqdm(_iter_lines(p), desc=f"[index] {name}", unit="line",
                  leave=False)
        for line in it:
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            datum = _datum(rec)
            for cdm_key, val in datum.items():
                if not isinstance(val, dict):
                    continue
                key = str(cdm_key).split(".")[-1]
                if key not in ENTITY_KEYS:
                    continue
                uuid = _unwrap_uuid(val.get("uuid"))
                if uuid is None:
                    continue
                types[str(uuid).upper()] = str(val.get("type") or key)

    index_path.parent.mkdir(parents=True, exist_ok=True)
    index_path.write_text(
        json.dumps({"manifest": manifest, "types": types}),
        encoding="utf-8",
    )
    print(f"[index] wrote {index_path} ({len(types):,} entities)", flush=True)
    return types


def _iter_lines(path: Path):
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield line


def convert(segments, types, raw: Path, out_path: Path,
            smoke_events: int = 0):
    """Pass 2: stream events, time-filter, resolve types, write 8-col CSV."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n_events = n_lines = 0
    with gzip.open(out_path, "wt", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(CSV_HEADER)
        for name, lo, hi in segments:
            p = raw / name
            if not p.exists():
                raise FileNotFoundError(f"missing member part: {p}")
            it = tqdm(_iter_lines(p), desc=f"[conv] {name}", unit="line",
                      leave=False)
            for line in it:
                n_lines += 1
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                datum = _datum(rec)
                for cdm_key, val in datum.items():
                    if str(cdm_key).split(".")[-1] != "Event" \
                            or not isinstance(val, dict):
                        continue
                    ts_nanos = val.get("timestampNanos", 0)
                    if isinstance(ts_nanos, dict):
                        ts_nanos = ts_nanos.get("long", ts_nanos.get("int", 0))
                    ts_nanos = int(ts_nanos or 0)
                    if lo is not None and ts_nanos < lo:
                        continue
                    if hi is not None and ts_nanos >= hi:
                        continue

                    rel = str(val.get("type", "<UNK>"))
                    subj = val.get("subject", {})
                    po = val.get("predicateObject", {})
                    src_u = _unwrap_uuid(subj)
                    dst_u = _unwrap_uuid(po)
                    src = str(src_u).upper() if src_u is not None else "<NULL>"
                    dst = str(dst_u).upper() if dst_u is not None else "<NULL>"
                    src_t = types.get(src, "<UNK>")
                    dst_t = types.get(dst, "<UNK>")

                    attr = ""
                    props = val.get("properties", {})
                    if isinstance(props, dict):
                        inner = props.get("map", props)
                        if isinstance(inner, dict):
                            attr = str(inner.get("exec", inner.get("path", "")))

                    writer.writerow([
                        src, src_t, dst, dst_t, rel, ts_nanos, "", attr,
                    ])
                    n_events += 1
                    if smoke_events and n_events >= smoke_events:
                        fh.flush()
                        print(f"[conv] smoke stop at {n_events:,} events",
                              flush=True)
                        return n_events, n_lines
    print(f"[conv] -> {out_path} events={n_events:,} lines={n_lines:,}",
          flush=True)
    return n_events, n_lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw/cadets")
    ap.add_argument("--outdir", default="D:/flashrt_orthrus")
    ap.add_argument("--index", default=None)
    ap.add_argument("--only", choices=("index", "benign7d", "test4d"),
                    default=None)
    ap.add_argument("--force-index", action="store_true")
    ap.add_argument("--smoke-events", type=int, default=0)
    ap.add_argument("--out", default=None,
                    help="explicit output path override (default: outdir/"
                         "benign7d.csv.gz or test4d.csv.gz)")
    args = ap.parse_args()

    raw = Path(args.raw)
    outdir = Path(args.outdir)
    index_path = Path(args.index or (outdir / "uuid_types_7d4d.json"))
    all_segments = list(BENIGN7D_SEGMENTS) + [
        s for s in TEST4D_SEGMENTS if s not in BENIGN7D_SEGMENTS
    ]

    if args.only in (None, "index"):
        types = build_index(all_segments, raw, index_path,
                            force=args.force_index)
    else:
        if not index_path.exists():
            raise FileNotFoundError(
                f"index not found: {index_path}; run --only index first")
        types = dict(json.loads(
            index_path.read_text(encoding="utf-8"))["types"])

    if args.only in (None, "benign7d"):
        convert(BENIGN7D_SEGMENTS, types, raw,
                Path(args.out) if args.out else outdir / "benign7d.csv.gz",
                smoke_events=args.smoke_events)
    if args.only in (None, "test4d"):
        convert(TEST4D_SEGMENTS, types, raw,
                Path(args.out) if args.out else outdir / "test4d.csv.gz",
                smoke_events=args.smoke_events)


if __name__ == "__main__":
    main()
