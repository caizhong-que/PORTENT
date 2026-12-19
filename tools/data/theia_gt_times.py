"""Locate THEIA E5 GT-node activity in the test stream."""
from __future__ import annotations

import collections
import csv
import gzip
import json
from datetime import datetime, timezone


def main() -> None:
    gt = set(json.load(open("data/processed/theia_e5/theia_e5_labels.json",
                            encoding="utf-8")))
    gt.discard("00000000-0000-0000-0000-000000000000")
    gt.discard("<NULL>")
    first = None
    slots: collections.Counter[int] = collections.Counter()
    hits: collections.Counter[str] = collections.Counter()
    rows = 0
    with gzip.open(
        "data/processed/theia_e5_dedup/theia_e5_test.csv.gz",
        "rt", encoding="utf-8", errors="replace", newline="",
    ) as fh:
        reader = csv.reader(fh)
        next(reader, None)  # skip header
        for row in reader:
            if len(row) < 6:
                continue
            ts = int(row[5])
            if first is None:
                first = ts
            if row[0] in gt or row[2] in gt:
                slot = (ts - first) // 15_000_000_000
                slots[slot] += 1
                hits[row[0] if row[0] in gt else row[2]] += 1
            rows += 1
    print(f"rows={rows:,} first={datetime.fromtimestamp(first / 1e9, tz=timezone.utc)}")
    print(f"GT nodes with events in test: {len(hits)}")
    for slot, c in sorted(slots.items()):
        t = datetime.fromtimestamp(
            (first + slot * 15_000_000_000) / 1e9, tz=timezone.utc
        ).strftime("%m-%d %H:%M")
        print(f"slot={slot} {t} events={c}")


if __name__ == "__main__":
    main()
