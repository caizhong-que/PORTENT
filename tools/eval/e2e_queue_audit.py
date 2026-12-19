"""Combine ingestion, window construction, and frozen scoring into an E2E queue."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def _summary(values: list[float]) -> dict:
    arr = np.asarray(values, dtype=np.float64)
    if not arr.size:
        return {
            "mean": 0.0,
            "p50": 0.0,
            "p95": 0.0,
            "p99": 0.0,
            "max": 0.0,
        }
    return {
        "mean": float(arr.mean()),
        "p50": float(np.percentile(arr, 50)),
        "p95": float(np.percentile(arr, 95)),
        "p99": float(np.percentile(arr, 99)),
        "max": float(arr.max()),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--metrics", required=True)
    parser.add_argument("--profile", required=True)
    parser.add_argument("--ingest", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--deadline", type=float, default=15.0)
    parser.add_argument("--cold-windows", type=int, default=10)
    args = parser.parse_args()

    metrics = json.loads(Path(args.metrics).read_text(encoding="utf-8"))
    profile = json.loads(Path(args.profile).read_text(encoding="utf-8"))
    ingest = json.loads(Path(args.ingest).read_text(encoding="utf-8"))
    score_s = list(
        metrics["efficiency"].get("latency_samples_s", [])
    )
    ingest_rows = ingest["windows"]
    n = min(len(score_s), len(ingest_rows))
    if n == 0:
        raise SystemExit("no paired latency samples")
    if len(score_s) != len(ingest_rows):
        raise SystemExit(
            "latency cardinality mismatch: "
            f"scoring={len(score_s)} ingestion={len(ingest_rows)}"
        )

    backlog = 0.0
    rows = []
    for i, (ing, score) in enumerate(zip(ingest_rows, score_s)):
        parse_s = float(ing["parse_seconds"])
        construct_s = float(ing["window_construction_seconds"])
        score_s_i = float(score)
        service_s = parse_s + construct_s + score_s_i
        wait_s = backlog
        completion_s = wait_s + service_s
        backlog = max(0.0, backlog + service_s - args.deadline)
        rows.append({
            "window_idx": int(ing["window_idx"]),
            "parse_s": parse_s,
            "window_construction_s": construct_s,
            "scoring_s": score_s_i,
            "service_s": service_s,
            "queue_wait_s": wait_s,
            "completion_latency_s": completion_s,
            "backlog_after_s": backlog,
            "deadline_miss": completion_s > args.deadline,
        })

    services = [r["service_s"] for r in rows]
    total_latencies = [r["completion_latency_s"] for r in rows]
    wait_values = [r["queue_wait_s"] for r in rows]
    cold = rows[:args.cold_windows]
    warm = rows[args.cold_windows:]
    stages = {
        name: {
            **value,
            "per_window_seconds": (
                value["seconds"] / max(1, int(profile.get("test_windows", 1)))
            ),
        }
        for name, value in profile.get("stages", {}).items()
    }
    report = {
        "deadline_seconds": args.deadline,
        "n_windows": len(rows),
        "n_events": int(ingest.get("n_events", 0)),
        "deadline_misses": int(sum(r["deadline_miss"] for r in rows)),
        "deadline_miss_rate": float(
            np.mean([r["deadline_miss"] for r in rows])
        ),
        "max_queue_wait_seconds": max(wait_values),
        "max_backlog_seconds": max(r["backlog_after_s"] for r in rows),
        "service_seconds": _summary(services),
        "completion_latency_seconds": _summary(total_latencies),
        "queue_wait_seconds": _summary(wait_values),
        "cold_start": _summary(
            [r["completion_latency_s"] for r in cold]
        ),
        "warm_start": _summary(
            [r["completion_latency_s"] for r in warm]
        ),
        "scoring_stage_totals": stages,
        "per_window": rows,
        "scope": (
            "single-worker sequential queue on the measured host; cadence is "
            "the configured 15-s window. Ingestion and construction are "
            "measured separately from frozen model scoring."
        ),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    lines = [
        "# End-to-end queue audit",
        "",
        report["scope"],
        "",
        f"- Windows: {report['n_windows']:,}",
        f"- Events: {report['n_events']:,}",
        f"- Deadline: {args.deadline:.1f} s",
        f"- Deadline misses: {report['deadline_misses']:,} "
        f"({report['deadline_miss_rate']:.2%})",
        f"- Max queue wait: {report['max_queue_wait_seconds']:.3f} s",
        f"- Max backlog: {report['max_backlog_seconds']:.3f} s",
        "",
        "| Measure | mean | p50 | p95 | p99 | max |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, key in (
        ("Service", "service_seconds"),
        ("Completion latency", "completion_latency_seconds"),
        ("Queue wait", "queue_wait_seconds"),
        ("Cold start", "cold_start"),
        ("Warm start", "warm_start"),
    ):
        row = report[key]
        lines.append(
            f"| {name} | {row['mean']:.3f} | {row['p50']:.3f} | "
            f"{row['p95']:.3f} | {row['p99']:.3f} | {row['max']:.3f} |"
        )
    out.with_suffix(".md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    print(
        f"[ok] misses={report['deadline_misses']}/{report['n_windows']} "
        f"p99={report['completion_latency_seconds']['p99']:.3f}s -> {out}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
