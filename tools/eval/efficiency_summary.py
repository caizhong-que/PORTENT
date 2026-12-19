"""Extract per-stream online-efficiency numbers for the paper table.

Reads the efficiency block of each E3 run's metrics.json and emits a
compact JSON used by Table "online_efficiency" and the released
artifact. Hardware: NVIDIA RTX 4060 (8 GB), 24 GB system memory.

Usage:
  python tools/eval/efficiency_summary.py
"""
from __future__ import annotations

import json
from pathlib import Path


RUNS = {
    "cadets_06": "outputs/cadets_attack06_15s_full/cadets_seed17_flashrt_rep/metrics.json",
    "cadets_12": "outputs/cadets_attack12_15s_full/cadets_seed17_flashrt_rep/metrics.json",
    "cadets_13": "outputs/cadets_attack13_15s_full/cadets_seed17_flashrt_rep/metrics.json",
    "theia_firefox": "outputs/theia_firefox_15s/theia_seed17_flashrt_rep/metrics.json",
    "theia_browser": "outputs/theia_browser_15s/theia_seed17_flashrt_rep/metrics.json",
    "clearscope": "outputs/clearscope_e3/clearscope_seed17_flashrt_rep/metrics.json",
}
NODE_RUNS = {
    "cadets_12": "outputs/cadets_attack12_15s_full/cadets_seed17_node_type_fnone/metrics.json",
    "theia_firefox": "outputs/theia_firefox_node_type/theia_seed17_node_type_fnone/metrics.json",
    "theia_browser": "outputs/theia_browser_node_type/theia_seed17_node_type_fnone/metrics.json",
    "clearscope": "outputs/clearscope_e3/clearscope_seed17_node_type_fnone/metrics.json",
}


def eff(path: str) -> dict:
    m = json.load(open(path, encoding="utf-8"))
    e = m.get("efficiency", {})
    wl = e.get("window_latency_ms", {})
    return {
        "test_windows": e.get("test_windows"),
        "test_events": e.get("test_events"),
        "inference_seconds": round(e.get("inference_seconds", 0), 1),
        "throughput_events_per_s": round(e.get("throughput_events_per_s", 0), 1),
        "latency_mean_s": round(wl.get("mean", 0) / 1000, 2),
        "latency_p95_s": round(wl.get("p95", 0) / 1000, 2),
        "peak_gpu_mb": round(e.get("peak_gpu_mb", 0), 1),
        "peak_cpu_mb": round(e.get("peak_cpu_mb", 0), 1),
    }


def main() -> None:
    out = {"note": ("Measured on NVIDIA RTX 4060 (8 GB), 24 GB system "
                    "memory, seed 17."),
           "portent": {k: eff(p) for k, p in RUNS.items()},
           "node_type": {k: eff(p) for k, p in NODE_RUNS.items()}}
    Path("outputs/cadets").mkdir(parents=True, exist_ok=True)
    Path("artifact/results").mkdir(parents=True, exist_ok=True)
    for dst in ("outputs/cadets/efficiency_e3.json",
                "artifact/results/efficiency_e3.json"):
        json.dump(out, open(dst, "w", encoding="utf-8"), indent=1)
        print(f"[saved] {dst}")
    for k in RUNS:
        print(f"{k:14s} P={out['portent'][k]['throughput_events_per_s']:.0f}/s "
              f"lat={out['portent'][k]['latency_mean_s']:.1f}s")


if __name__ == "__main__":
    main()
