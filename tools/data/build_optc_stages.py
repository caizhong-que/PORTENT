"""Build OpTC attack-stage windows for the node--window label protocol.

OpTC's public ground truth is a per-scenario list of attack time windows
(e.g. the red-team activity spreadsheet shipped with OpTC-data). This tool
normalizes any of the common encodings into the same ``attack_stages.json``
format used by the E3 datasets:

    [{"id": "s1", "start_ns": ..., "end_ns": ..., "description": "..."}]

Accepted input encodings (CSV/TSV, header row required):
  - epoch seconds:        start, end
  - epoch milliseconds:   start_ms, end_ms
  - ISO-8601 timestamps:  start_iso, end_iso
  - a single ``timestamp`` column plus ``duration_seconds``

Example:
    python tools/data/build_optc_stages.py \
        --input data/raw/optc_attacks.csv --output data/raw/optc_attack_stages.json
"""
from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path


NANOS = 1_000_000_000


def _parse_time(value: str, is_ms: bool) -> int:
    value = value.strip()
    try:
        if is_ms:
            return int(float(value) * 1_000_000)
        return int(float(value) * NANOS)
    except ValueError:
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return int(dt.timestamp() * NANOS)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    rows = []
    with open(args.input, "r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        rows = list(reader)
    if not rows:
        raise SystemExit("empty input file")

    first = rows[0]
    keys = {k.strip().lower() for k in first}
    if "start_ms" in keys and "end_ms" in keys:
        start_k, end_k, is_ms = "start_ms", "end_ms", True
    elif "start" in keys and "end" in keys:
        start_k, end_k, is_ms = "start", "end", False
    elif "start_iso" in keys and "end_iso" in keys:
        start_k, end_k, is_ms = "start_iso", "end_iso", False
    elif "timestamp" in keys and "duration_seconds" in keys:
        start_k, end_k, is_ms = "timestamp", "duration_seconds", False
        rows = [
            {
                **row,
                "end": str(
                    int(float(row["timestamp"]) * NANOS)
                    + int(float(row["duration_seconds"])) * NANOS
                ),
                "start": row["timestamp"],
            }
            for row in rows
        ]
        start_k, end_k, is_ms = "start", "end", False
    else:
        raise SystemExit(
            "unsupported columns; need start/end, start_ms/end_ms, "
            "start_iso/end_iso, or timestamp/duration_seconds"
        )

    stages = []
    for i, row in enumerate(rows):
        start_ns = _parse_time(row[start_k], is_ms)
        end_ns = _parse_time(row[end_k], is_ms)
        stages.append({
            "id": row.get("attack_id") or row.get("id") or f"s{i + 1}",
            "start_ns": start_ns,
            "end_ns": end_ns,
            "description": row.get("description", ""),
        })

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(stages, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"[ok] optc: {len(stages)} attack stages -> {output}")


if __name__ == "__main__":
    main()
