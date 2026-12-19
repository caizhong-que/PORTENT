"""Measure parser and window-construction latency without model inference."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import run as pipeline


class TimedEventIterator:
    """Attribute generator-advance time to CSV parsing, not scoring."""

    def __init__(self, iterator):
        self.iterator = iter(iterator)
        self.parse_seconds = 0.0

    def __iter__(self):
        return self

    def __next__(self):
        t0 = time.perf_counter()
        value = next(self.iterator)
        self.parse_seconds += time.perf_counter() - t0
        return value


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    cfg = pipeline.load_config(args.config)
    dataset = cfg["data"]["dataset"]
    raw_dir = cfg["data"]["raw_dir"]
    attack_path = cfg["data"].get("attack_path") or str(
        Path(raw_dir) / f"{dataset}_attack.jsonl"
    )
    events = TimedEventIterator(
        pipeline.stream_events(
            dataset,
            attack_path,
            cfg["data"].get("attack_index_path"),
            data_format=cfg["data"].get("format", ""),
        )
    )
    wz = pipeline.Windowizer(
        cfg["windows"]["L_w"],
        cfg["windows"]["L_g"],
        cfg["windows"]["max_live_windows"],
        max_context_events=int(
            cfg["windows"].get("max_context_events", 0) or 0
        ),
        context_policy=cfg["windows"].get("context_policy", "recent"),
        tier_recent_seconds=cfg["windows"].get(
            "tier_recent_seconds", 300.0
        ),
        aggregate_events=bool(
            cfg["windows"].get("aggregate_events", False)
        ),
        max_unique_events=int(
            cfg["windows"].get("max_unique_events", 20000) or 0
        ),
    )
    offset = int(cfg["data"].get("test_window_offset", 0) or 0)
    limit = int(cfg["data"].get("limit_test_windows", 0) or 0)
    windows = []
    emitted = 0
    iterator = iter(wz.process(events))
    while True:
        parse_before = events.parse_seconds
        t0 = time.perf_counter()
        try:
            win = next(iterator)
        except StopIteration:
            break
        total_s = time.perf_counter() - t0
        parse_s = events.parse_seconds - parse_before
        if win.idx < offset:
            win.ctx_events.clear()
            continue
        windows.append({
            "window_idx": int(win.idx),
            "t_start": float(win.t_start),
            "t_end": float(win.t_end),
            "cur_events": int(win.raw_cur_n or len(win.cur_events)),
            "ctx_events": int(len(win.ctx_events)),
            "parse_seconds": parse_s,
            "window_construction_seconds": max(0.0, total_s - parse_s),
            "ingest_total_seconds": total_s,
        })
        emitted += 1
        win.ctx_events.clear()
        win.raw_cur_events.clear()
        if limit and emitted >= limit:
            break

    report = {
        "config": str(Path(args.config)),
        "dataset": dataset,
        "deadline_seconds": float(cfg["windows"]["L_w"]),
        "n_windows": len(windows),
        "n_events": int(sum(w["cur_events"] for w in windows)),
        "windows": windows,
        "note": (
            "The first yielded window includes source warm-up. "
            "'window_construction_seconds' includes window bookkeeping, "
            "context selection/copy, and event aggregation."
        ),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[ok] {len(windows)} windows -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
