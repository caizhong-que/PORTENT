"""Gate 1: strict online feasibility from a run's efficiency block.

Input: a metrics.json produced by run.py with `efficiency.latency_samples_s`.
The queue model is deliberately simple and conservative: one 15-s window
arrives every 15 s, and each window's service time is its measured score
latency.  Backlog is measured in seconds of unprocessed work.
"""
from __future__ import annotations

import argparse
import json
import statistics

import numpy as np


def pct(xs: list[float], q: float) -> float:
    return float(np.percentile(np.asarray(xs, dtype=float), q))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("metrics")
    ap.add_argument("--window-s", type=float, default=15.0)
    ap.add_argument("--max-utilization", type=float, default=0.8)
    args = ap.parse_args()

    m = json.load(open(args.metrics, encoding="utf-8"))
    eff = m["efficiency"]
    lat = eff.get("latency_samples_s")
    if not lat:
        raise SystemExit(
            "No latency_samples_s: rerun with the current run.py instrumentation"
        )
    lat = [float(x) for x in lat]
    mean = statistics.fmean(lat)
    p50, p95, p99 = pct(lat, 50), pct(lat, 95), pct(lat, 99)
    mx = max(lat)
    arrival = float(eff.get("stream_arrival_events_per_s", 0.0))
    throughput = float(eff.get("throughput_events_per_s", 0.0))
    util = arrival / max(1e-9, throughput)

    backlog = 0.0
    max_backlog = 0.0
    backlog_s = []
    for service in lat:
        backlog = max(0.0, backlog + service - args.window_s)
        max_backlog = max(max_backlog, backlog)
        backlog_s.append(backlog)

    print(f"windows={len(lat)}")
    print(f"latency_s mean={mean:.3f} p50={p50:.3f} "
          f"p95={p95:.3f} p99={p99:.3f} max={mx:.3f}")
    print(f"arrival={arrival:.1f} events/s throughput={throughput:.1f} "
          f"utilization={util:.3f}")
    print(f"backlog_s max={max_backlog:.1f} final={backlog:.1f}")
    strict = (p99 < args.window_s) and (util < args.max_utilization)
    print(f"GATE1={'PASS' if strict else 'FAIL'} "
          f"(p99<{args.window_s:g}s and utilization<{args.max_utilization:g})")
    if not strict:
        print("Interpretation: declare asynchronous window scoring with "
              "bounded lag, or reduce per-window work before claiming real-time.")


if __name__ == "__main__":
    main()
