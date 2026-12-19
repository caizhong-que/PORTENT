"""Aggregate per-seed runs into the paper's Mean +/- SD tables.

Scans ``<runs_dir>/<dataset>_seed<seed><tag>/metrics.json`` for the paper
seeds and produces a Markdown table (and optional CSV) with mean and
standard deviation for every numeric metric, including detection delay and
efficiency fields. This is the tool that fills Tables 2/4/5 columns that
are reported as "Mean +/- Standard Deviation over five seeds".

Usage:
    python tools/eval/aggregate_runs.py --dataset cadets \
        --runs-dir runs --tag "" --seeds 17,29,41,53,67 \
        [--out table.md] [--csv table.csv]
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path


METRIC_FIELDS = [
    "auprc", "auroc", "precision", "recall", "f1", "fpr",
    "fp_per_million_events", "alerts_per_host_hour", "n_alerts",
    "false_positives", "threshold",
]
DELAY_FIELDS = [
    "stage_recall", "median_delay", "p95_delay", "p99_delay",
    "undetected_stages", "detected_stages",
]
EFFICIENCY_FIELDS = [
    "throughput_events_per_s", "signature_time_s", "recompute_ratio",
]


def _collect(metrics: dict, prefix: str, fields: list[str]) -> dict:
    out = {}
    for f in fields:
        val = metrics.get(f)
        if isinstance(val, (int, float)):
            out[f"{prefix}{f}"] = float(val)
    sub = metrics.get(prefix.rstrip("_")) if prefix else metrics
    if isinstance(sub, dict):
        for f in fields:
            if f in sub and isinstance(sub[f], (int, float)):
                out[f"{prefix}{f}"] = float(sub[f])
    return out


def load_runs(runs_dir: Path, dataset: str, tag: str,
              seeds: list[int]) -> dict[int, dict]:
    runs = {}
    missing = []
    for seed in seeds:
        d = runs_dir / f"{dataset}_seed{seed}{tag}"
        metrics_path = d / "metrics.json"
        if not metrics_path.exists():
            missing.append(seed)
            continue
        with open(metrics_path, "r", encoding="utf-8") as fh:
            metrics = json.load(fh)
        row = {}
        row.update(_collect(metrics, "", METRIC_FIELDS))
        row.update(_collect(metrics, "delay_", DELAY_FIELDS))
        row.update(
            _collect(metrics.get("efficiency", {}), "eff_", EFFICIENCY_FIELDS)
        )
        cache = metrics.get("cache", {})
        if isinstance(cache, dict):
            for l in range(0, 3):
                key = f"L{l}_hit_rate"
                if key in cache:
                    row[f"cache_{key}"] = float(cache[key])
            if "delta_score" in cache:
                row["cache_delta_score"] = float(cache["delta_score"])
            if "prediction_agreement" in cache:
                row["cache_prediction_agreement"] = float(
                    cache["prediction_agreement"]
                )
        runs[seed] = row
    if missing:
        print(f"[warn] missing runs for seeds: {missing}")
    return runs


def summarize(runs: dict[int, dict]) -> list[tuple[str, float, float]]:
    keys: list[str] = []
    for row in runs.values():
        for k in row:
            if k not in keys:
                keys.append(k)
    out = []
    for k in keys:
        vals = [row[k] for row in runs.values() if k in row]
        if not vals:
            continue
        mean = statistics.fmean(vals)
        sd = statistics.stdev(vals) if len(vals) > 1 else 0.0
        out.append((k, mean, sd))
    return out


def format_value(mean: float, sd: float) -> str:
    if abs(mean) >= 100:
        return f"{mean:.1f}±{sd:.1f}"
    if abs(mean) >= 1:
        return f"{mean:.3f}±{sd:.3f}"
    return f"{mean:.4f}±{sd:.4f}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--runs-dir", default="runs")
    ap.add_argument("--tag", default="",
                    help="experiment suffix, e.g. _seq or _fcurrent_state")
    ap.add_argument("--seeds", default="17,29,41,53,67")
    ap.add_argument("--out", default=None, help="markdown output path")
    ap.add_argument("--csv", default=None, help="csv output path")
    args = ap.parse_args()

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    runs = load_runs(
        Path(args.runs_dir), args.dataset, args.tag, seeds
    )
    if not runs:
        raise SystemExit("no runs found")
    summary = summarize(runs)

    lines = [
        f"# {args.dataset} (tag='{args.tag}') "
        f"Mean±SD over seeds {args.seeds}",
        "",
        "| Metric | Mean±SD |",
        "|---|---|",
    ]
    for key, mean, sd in summary:
        lines.append(f"| {key} | {format_value(mean, sd)} |")
    table = "\n".join(lines)
    print(table)

    if args.out:
        Path(args.out).write_text(table + "\n", encoding="utf-8")
        print(f"[ok] wrote {args.out}")
    if args.csv:
        with open(args.csv, "w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(["metric", "mean", "sd"])
            for key, mean, sd in summary:
                writer.writerow([key, f"{mean:.10f}", f"{sd:.10f}"])
        print(f"[ok] wrote {args.csv}")


if __name__ == "__main__":
    main()
