"""Reconcile PORTENT prediction timestamps and stage recall.

Older seed-17 prediction files predate the output `t_end` field. Because all
seeds for a CADETS day use the same materialized window manifest, the missing
value can be recovered from seed 29 by joining on (window_idx, host). Stage
recall is then recomputed against only the stages intersecting that test span.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


DAYS = [
    ("2018-04-06", "v4_06", "06"),
    ("2018-04-12", "v4_12", "12"),
    ("2018-04-13", "v4_13", "13"),
]


def relevant_stages(stages: list[dict], t_end: pd.Series) -> list[dict]:
    ts = (t_end.astype("float64") * 1e9).astype("int64")
    start, end = int(ts.min()), int(ts.max())
    return [
        stage for stage in stages
        if int(stage["end_ns"]) >= start and int(stage["start_ns"]) <= end
    ]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--outputs", default="outputs")
    ap.add_argument("--labels-dir", default="data/processed/cadets_e3")
    ap.add_argument(
        "--out",
        default="outputs/_baselines/portent_stage_reconciled.json",
    )
    args = ap.parse_args()

    root = Path(args.outputs)
    labels_dir = Path(args.labels_dir)
    all_stages = json.loads(
        (labels_dir / "attack_stages.json").read_text(encoding="utf-8")
    )
    report = {}

    for seed in (17, 29, 41):
        report[str(seed)] = {}
        for day, folder, suffix in DAYS:
            pred_path = (
                root / folder / f"cadets_seed{seed}_flashrt_rep"
                / "predictions.parquet"
            )
            pred = pd.read_parquet(pred_path)
            if "t_end" not in pred.columns:
                reference_path = (
                    root / folder / "cadets_seed29_flashrt_rep"
                    / "predictions.parquet"
                )
                reference = pd.read_parquet(
                    reference_path, columns=["window_idx", "host", "t_end"]
                ).drop_duplicates(["window_idx", "host"])
                pred = pred.merge(
                    reference, on=["window_idx", "host"], how="left",
                    validate="many_to_one",
                )
                if pred["t_end"].isna().any():
                    raise ValueError(
                        f"unmatched window timestamps in {pred_path}"
                    )

            labels = {
                str(value).strip().upper()
                for value in json.loads(
                    (labels_dir / f"cadets_labels_{suffix}.json").read_text(
                        encoding="utf-8"
                    )
                )
            }
            pred["entity"] = pred["entity"].astype(str).str.strip().str.upper()
            stages = relevant_stages(all_stages, pred["t_end"])
            ts_ns = (pred["t_end"] * 1e9).astype("int64")
            predicted = pred["prediction"].astype(bool)
            stage_rows = []
            for stage in stages:
                in_stage = ts_ns.between(
                    int(stage["start_ns"]), int(stage["end_ns"])
                )
                malicious = in_stage & pred["entity"].isin(labels)
                hit = malicious & predicted
                first_hit = (
                    float(pred.loc[hit, "t_end"].min()
                          - int(stage["start_ns"]) / 1e9)
                    if hit.any() else None
                )
                stage_rows.append({
                    "stage_id": stage["id"],
                    "positive_rows": int(malicious.sum()),
                    "positive_entities": int(
                        pred.loc[malicious, "entity"].nunique()
                    ),
                    "predicted_positive_rows": int(hit.sum()),
                    "detected": bool(hit.any()),
                    "first_delay_s": first_hit,
                })
            report[str(seed)][day] = {
                "n_stages": len(stage_rows),
                "detected_stages": sum(s["detected"] for s in stage_rows),
                "stage_recall": (
                    sum(s["detected"] for s in stage_rows) / len(stage_rows)
                    if stage_rows else None
                ),
                "stages": stage_rows,
            }

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(
        json.dumps(report, indent=1), encoding="utf-8"
    )
    print(f"[ok] wrote {args.out}")


if __name__ == "__main__":
    main()
