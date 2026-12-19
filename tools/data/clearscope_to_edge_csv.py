"""Stream raw DARPA E3 CLEARSCOPE CDM tar.gz -> 8-column compact edge CSV.

CLEARSCOPE E3 uses an Android emulator whose device clock is ~65 days behind
UTC (event timestamps appear in Jan--Feb 2018 while E3 ran in April 2018).
ORTHRUS's protocol slices by day index, which is invariant to a constant
clock shift.  This script instead recovers the shift empirically: the known
attack window (2018-04-11 13:54--14:48 UTC, per ORTHRUS config) is matched
against the device timestamps of the official GT nodes, and that shift is
applied to all events so real-time day boundaries can be used.

Usage:
  python tools/data/clearscope_to_edge_csv.py
      --raw data/raw/clearscope
      --outdir data/processed/clearscope_e3
      --gt baselines/orthrus/Ground_Truth/darpa/darpa/E3-CLEARSCOPE/node_clearscope_e3_firefox_0411.csv
"""
from __future__ import annotations

import argparse
import calendar
import csv
import gzip
import io
import json
from datetime import datetime
from pathlib import Path

from tqdm.auto import tqdm


TARS = [
    "ta1-clearscope-e3-official.json.tar.gz",
    "ta1-clearscope-e3-official-1.json.tar.gz",
    "ta1-clearscope-e3-official-2.json.tar.gz",
]

# ORTHRUS E3-CLEARSCOPE protocol (src/config.py): benign Apr 3,4,5,7,8,9,10;
# val Apr 2; test Apr 11,12; attack 2018-04-11 13:54--14:48.
ATTACK_START = calendar.timegm(
    datetime(2018, 4, 11, 13, 54, 0).timetuple()) * 10**9
ATTACK_END = calendar.timegm(
    datetime(2018, 4, 11, 14, 48, 0).timetuple()) * 10**9

BENIGN_DAYS = [3, 4, 5, 7, 8, 9, 10]
TEST_DAYS = [11, 12]

ENTITY_KEYS = (
    "Subject", "FileObject", "NetFlowObject", "SrcSinkObject",
    "UnnamedPipeObject", "MemoryObject", "Principal", "RegistryKeyObject",
)
CSV_HEADER = ["actorID", "actor_type", "objectID", "object_type",
              "action", "timestamp", "exec", "path"]


def utc_ns(y, m, d, hh=0, mm=0, ss=0) -> int:
    return int(calendar.timegm(datetime(y, m, d, hh, mm, ss).timetuple())) * 10**9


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


def _iter_member_lines(f):
    for line in io.TextIOWrapper(f, encoding="utf-8", errors="replace"):
        line = line.strip()
        if line:
            yield line


def iter_all_lines(raw: Path):
    for tar_name in TARS:
        tar_path = raw / tar_name
        if not tar_path.exists():
            raise FileNotFoundError(f"missing tar: {tar_path}")
        with __import__("tarfile").open(tar_path, "r:gz") as tf:
            member = tf.next()
            while member is not None:
                f = tf.extractfile(member)
                it = tqdm(_iter_member_lines(f),
                          desc=f"[stream] {member.name}", unit="line",
                          leave=False)
                for line in it:
                    yield line
                member = tf.next()


def load_gt(raw_gt: Path) -> set[str]:
    nodes = set()
    with open(raw_gt, "r", encoding="utf-8") as fh:
        for row in csv.reader(fh):
            if row and str(row[0]).strip():
                nodes.add(str(row[0]).strip().upper())
    return nodes


def build_index_and_gt_timing(raw: Path, gt: set[str], index_path: Path):
    """Pass 1: uuid->type + device-time distribution of GT-node events."""
    types: dict[str, str] = {}
    gt_times: list[int] = []
    tmin = tmax = None
    n_events = 0
    for line in iter_all_lines(raw):
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        datum = _datum(rec)
        for cdm_key, val in datum.items():
            key = str(cdm_key).split(".")[-1]
            if not isinstance(val, dict):
                continue
            if key in ENTITY_KEYS:
                uuid = _unwrap_uuid(val.get("uuid"))
                if uuid is not None:
                    types[str(uuid).upper()] = str(val.get("type") or key)
            elif key == "Event":
                ts = val.get("timestampNanos")
                if isinstance(ts, dict):
                    ts = ts.get("long", ts.get("int", 0))
                ts = int(ts or 0)
                n_events += 1
                if ts:
                    if tmin is None or ts < tmin:
                        tmin = ts
                    if tmax is None or ts > tmax:
                        tmax = ts
                    subj = _unwrap_uuid(val.get("subject"))
                    po = _unwrap_uuid(val.get("predicateObject"))
                    if (subj and str(subj).upper() in gt) or (
                            po and str(po).upper() in gt):
                        gt_times.append(ts)
    index_path.parent.mkdir(parents=True, exist_ok=True)
    index_path.write_text(json.dumps(types), encoding="utf-8")
    print(f"[index] wrote {index_path} ({len(types):,} entities, "
          f"{n_events:,} events)", flush=True)
    return types, gt_times, tmin, tmax


def day_bounds(shift: int, day: int) -> tuple[int, int]:
    lo = utc_ns(2018, 4, day) + shift
    hi = utc_ns(2018, 4, day + 1) + shift
    return lo, hi


def convert(types, raw: Path, benign_path: Path, test_path: Path,
            shift: int, smoke_events: int = 0):
    """Single pass over the corpus; classify each shifted event by day."""
    benign_path.parent.mkdir(parents=True, exist_ok=True)
    benign_segs = [day_bounds(shift, d) for d in BENIGN_DAYS]
    test_segs = [day_bounds(shift, d) for d in TEST_DAYS]

    def in_segs(ts, segs):
        return any(lo <= ts < hi for lo, hi in segs)

    n_benign = n_test = n_lines = 0
    with gzip.open(benign_path, "wt", encoding="utf-8",
                   newline="") as bfh, gzip.open(test_path, "wt",
                                                 encoding="utf-8",
                                                 newline="") as tfh:
        bw = csv.writer(bfh)
        tw = csv.writer(tfh)
        bw.writerow(CSV_HEADER)
        tw.writerow(CSV_HEADER)
        for line in iter_all_lines(raw):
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
                ts = val.get("timestampNanos")
                if isinstance(ts, dict):
                    ts = ts.get("long", ts.get("int", 0))
                ts = int(ts or 0) + shift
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
                row = [src, src_t, dst, dst_t, rel, ts, "", attr]
                if in_segs(ts, benign_segs):
                    bw.writerow(row)
                    n_benign += 1
                elif in_segs(ts, test_segs):
                    tw.writerow(row)
                    n_test += 1
                if smoke_events and (n_benign + n_test) >= smoke_events:
                    bfh.flush()
                    tfh.flush()
                    print(f"[conv] smoke stop at {n_benign + n_test:,}",
                          flush=True)
                    return n_benign, n_test, n_lines
    print(f"[conv] benign={n_benign:,} test={n_test:,} "
          f"lines={n_lines:,}", flush=True)
    return n_benign, n_test, n_lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw/clearscope")
    ap.add_argument("--outdir", default="data/processed/clearscope_e3")
    ap.add_argument("--gt", default=(
        "baselines/orthrus/Ground_Truth/darpa/darpa/E3-CLEARSCOPE/"
        "node_clearscope_e3_firefox_0411.csv"))
    ap.add_argument("--shift", type=float, default=None,
                    help="clock shift in days (default: inferred from GT)")
    ap.add_argument("--smoke-events", type=int, default=0)
    args = ap.parse_args()
    raw = Path(args.raw)
    outdir = Path(args.outdir)
    gt = load_gt(Path(args.gt))
    print(f"[gt] {len(gt)} GT nodes")
    shift = None
    if args.shift is None:
        types, gt_times, tmin, tmax = build_index_and_gt_timing(
            raw, gt, outdir / "uuid_types_clearscope_e3.json")
        import statistics
        if gt_times:
            med = statistics.median(gt_times)
            import datetime as _dt
            fmt = lambda x: _dt.datetime.fromtimestamp(
                x / 1e9, tz=_dt.timezone.utc).strftime("%m-%d %H:%M:%S")
            print(f"[shift] GT events in device time: n={len(gt_times)} "
                  f"median={fmt(med)} min={fmt(min(gt_times))} "
                  f"max={fmt(max(gt_times))}")
            shift = (ATTACK_START + (ATTACK_END - ATTACK_START) / 2) - med
            print(f"[shift] inferred shift = {shift / 86400e9:.4f} days "
                  f"({shift / 1e9:.0f} s)")
        else:
            raise SystemExit("[shift] no GT-node events found; pass --shift")
    else:
        shift = int(args.shift * 86400 * 1e9)
        types = json.loads(
            (outdir / "uuid_types_clearscope_e3.json").read_text(
                encoding="utf-8"))
    convert(types, raw, outdir / "clearscope_benign7d.csv.gz",
            outdir / "clearscope_test2d.csv.gz", shift,
            smoke_events=args.smoke_events)


if __name__ == "__main__":
    main()
