"""Probe an E5 8-column CSV for window density and attack-span sizing.

Streams a converted E5 edge CSV (8 columns, timestamp in ns) once and
computes, per 15s detection slot, the event count over the whole file.
Then, for every attack stage in the stages JSON, it reports:

  * offset_idx   - window slot index (relative to the first event in the
                   file) where the attack starts, minus a configurable
                   pre-roll
  * span_slots   - number of 15s slots in [start-pre, end+post]
  * non_empty    - slots in the span that contain at least one event
                   (only these are materialized as test windows)
  * events       - total events in the span
  * density      - mean / p95 / max events per non-empty slot

The offsets and limits feed the E5 smoke configs
(data.test_window_offset / data.limit_test_windows).

Usage:
  python tools/data/e5_smoke_probe.py \
      --csv data/processed/cadets_e5_dedup/cadets_e5_test.csv.gz \
      --stages data/processed/cadets_e5/cadets_e5_attack_stages.json \
      --labels data/processed/cadets_e5/cadets_e5_labels.json \
      --out data/processed/cadets_e5/cadets_e5_test_slots.json \
      --pre-windows 4 --post-windows 8
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
from collections import Counter
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True, help="E5 8-column edge CSV (gz)")
    ap.add_argument("--stages", required=True,
                    help="attack stages JSON (start_ns/end_ns)")
    ap.add_argument("--labels", required=True,
                    help="GT node-id list JSON (positive entities)")
    ap.add_argument("--out", required=True,
                    help="output JSON with slot counts + span report")
    ap.add_argument("--pre-windows", type=int, default=4,
                    help="pre-roll windows before each attack start")
    ap.add_argument("--post-windows", type=int, default=8,
                    help="post-roll windows after each attack end")
    args = ap.parse_args()

    L_W_NS = 15 * 10**9
    stages = json.loads(Path(args.stages).read_text(encoding="utf-8"))
    labels = set(json.loads(Path(args.labels).read_text(encoding="utf-8")))
    # Null/placeholder UUIDs and "<NULL>" are structural, not attack nodes.
    labels.discard("00000000-0000-0000-0000-000000000000")
    labels.discard("<NULL>")
    labels.discard("<UNK>")
    first_ts: int | None = None
    slots: Counter[int] = Counter()
    stage_gt: list[set[str]] = [set() for _ in stages]
    n_rows = 0

    with gzip.open(args.csv, "rt", encoding="utf-8", errors="replace",
                   newline="") as fh:
        r = csv.reader(fh)
        header = next(r, None)
        if header is not None and len(header) < 6:
            raise SystemExit(f"[probe] unexpected header: {header}")
        for row in r:
            if len(row) < 6 or not row[5]:
                continue
            n_rows += 1
            try:
                ts = int(row[5])
            except ValueError:
                continue
            if first_ts is None:
                first_ts = ts
            slot = (ts - first_ts) // L_W_NS
            slots[slot] += 1
            if labels:
                for i, st in enumerate(stages):
                    if int(st["start_ns"]) <= ts <= int(st["end_ns"]):
                        if row[0] in labels:
                            stage_gt[i].add(row[0])
                        if len(row) > 2 and row[2] in labels:
                            stage_gt[i].add(row[2])

    if first_ts is None:
        raise SystemExit("[probe] no events found")

    total_non_empty = len(slots)
    total_events = sum(slots.values())
    report = {
        "csv": args.csv,
        "first_ts": first_ts,
        "rows": n_rows,
        "total_events": total_events,
        "total_non_empty_slots": total_non_empty,
        "gt_total": len(labels),
        "stages": [],
    }

    for i, st in enumerate(stages):
        start_ns = int(st["start_ns"])
        end_ns = int(st["end_ns"])
        pre = args.pre_windows * L_W_NS
        post = args.post_windows * L_W_NS
        lo = start_ns - pre
        hi = end_ns + post
        lo_idx = max(0, (lo - first_ts) // L_W_NS)
        hi_idx = (hi - first_ts) // L_W_NS
        span = [(i, c) for i, c in slots.items() if lo_idx <= i <= hi_idx]
        span_events = sum(c for _, c in span)
        densities = sorted(c for _, c in span)
        nz = len(densities)
        p95 = (densities[int(0.95 * len(densities))] if densities else 0)
        report["stages"].append({
            "id": st["id"],
            "start_ns": start_ns,
            "end_ns": end_ns,
            "offset_idx": lo_idx,
            "span_slots": hi_idx - lo_idx + 1,
            "non_empty": nz,
            "events": span_events,
            "density_mean": span_events / max(1, nz),
            "density_p95": p95,
            "density_max": max(densities) if densities else 0,
            "gt_nodes_in_span": len(stage_gt[i]),
        })

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"[probe] {args.csv}")
    print(f"  rows={n_rows:,} events={total_events:,} gt_total={len(labels)} "
          f"non_empty_slots={total_non_empty:,} first_ts={first_ts}")
    for st in report["stages"]:
        print(f"  {st['id']}: offset={st['offset_idx']} "
              f"span={st['span_slots']} non_empty={st['non_empty']} "
              f"events={st['events']:,} gt={st['gt_nodes_in_span']} "
              f"mean={st['density_mean']:.0f} "
              f"p95={st['density_p95']:.0f} max={st['density_max']:,}")
    print(f"[probe] wrote {args.out}")


if __name__ == "__main__":
    main()
