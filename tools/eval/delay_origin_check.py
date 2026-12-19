"""Do the reported detection delays come from a late alert, or a time origin?

`detection_delay` (src/eval/metrics.py) measures

    delay = (end of the first window that flags any node of the stage)
            - (the stage's first malicious event)

and reports 2,728 s for CADETS 4/12 and 6,333 s for THEIA Firefox. Per-entity,
the same runs alert 0-3 windows after an entity's first labelled window.
This script puts the two definitions on one clock: it converts every alerting
node--window to absolute time and compares it with the stage interval, so we
can see whether the detector is late or whether the two ends of the subtraction
are measured from different events.

Usage:
  python tools/eval/delay_origin_check.py
"""
from __future__ import annotations

import gzip
import json
from pathlib import Path

import pandas as pd

L_W = 15.0

CASES = {
    "cadets_06": (
        "data/processed/cadets_e3/cadets_attack06_15s.csv.gz",
        "outputs/cadets_attack06_15s_full/cadets_seed17_flashrt_rep",
        "CADETS",
    ),
    "cadets_12": (
        "data/processed/cadets_e3/cadets_attack12_15s.csv.gz",
        "outputs/cadets_attack12_15s_full/cadets_seed17_flashrt_rep",
        "CADETS",
    ),
    "cadets_13": (
        "data/processed/cadets_e3/cadets_attack13_15s.csv.gz",
        "outputs/cadets_attack13_15s_full/cadets_seed17_flashrt_rep",
        "CADETS",
    ),
}


def _first_timestamp(csv_path: str) -> float:
    with gzip.open(csv_path, "rt", encoding="utf-8", errors="replace") as fh:
        header = fh.readline().rstrip("\n").split(",")
        t_i = header.index("timestamp")
        first = None
        for line in fh:
            parts = line.split(",")
            if len(parts) <= t_i:
                continue
            ts = float(parts[t_i]) / 1e9
            first = ts if first is None else min(first, ts)
            if first is not None and ts > first:
                # timestamps are ordered; the first line is the minimum
                break
    return first


def main() -> None:
    stages = json.loads(
        Path("data/processed/cadets_e3/attack_stages.json").read_text("utf-8")
    )
    out = {}
    for name, (csv_path, run_dir, dataset) in CASES.items():
        t0 = _first_timestamp(csv_path)
        m = json.loads(Path(run_dir, "metrics.json").read_text("utf-8"))
        theta = m["threshold"]
        df = pd.read_parquet(
            Path(run_dir, "predictions.parquet"),
            columns=["window_idx", "entity", "final_score", "label"],
        )
        alerts = df[df["final_score"] > theta].copy()
        alerts["t_end"] = t0 + (alerts["window_idx"] + 1) * L_W
        rec = {"t0": t0, "n_alerts": int(len(alerts)), "stages": []}
        for st in stages:
            if st.get("dataset") != dataset:
                continue
            s, e = st["start_ns"] / 1e9, st["end_ns"] / 1e9
            # Which alerts land inside this stage's interval?
            in_stage = alerts[(alerts["t_end"] >= s) & (alerts["t_end"] <= e)]
            if len(in_stage):
                first = float(in_stage["t_end"].min())
                rec["stages"].append({
                    "id": st["id"],
                    "stage_start": s,
                    "stage_end": e,
                    "first_alert_in_stage": first,
                    "delay_from_stage_start_s": first - s,
                    "n_alerts_in_stage": int(len(in_stage)),
                })
        out[name] = rec
        print(f"[ok] {name}: {rec['n_alerts']} alerts, "
              f"{len(rec['stages'])} stages with an alert inside")
        for s in rec["stages"]:
            print(f"     {s['id']}: start {s['stage_start']:.0f} "
                  f"delay {s['delay_from_stage_start_s']:.0f}s "
                  f"alerts_in_stage {s['n_alerts_in_stage']}")

    dst = Path("outputs/_audit/delay_origin_check.json")
    dst.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"[saved] {dst}")


if __name__ == "__main__":
    main()
