"""Summarize PORTENT, Graph+Forecasting, and NodeType across seeds."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


DAYS = ("06", "12", "13")
SEEDS = (17, 29, 41)


def metric_dir(root: Path, method: str, day: str, seed: int) -> Path:
    if method == "PORTENT":
        return root / "outputs" / f"v4_{day}" / f"cadets_seed{seed}_flashrt_rep"
    if method == "Graph+Forecast":
        return root / "outputs" / f"v4_{day}" / f"cadets_seed{seed}_graph"
    if method == "NodeType":
        return (
            root / "outputs" / f"cadets_attack{day}_15s_full"
            / f"cadets_seed{seed}_node_type_fnone"
        )
    raise ValueError(method)


def entity_top2_from_predictions(path: Path) -> dict:
    df = pd.read_parquet(
        path, columns=["entity", "label", "final_score"]
    ).dropna(subset=["entity", "label", "final_score"])
    ent = df.groupby("entity", as_index=False).agg(
        label=("label", "max"),
        score=(
            "final_score",
            lambda x: float(
                np.sort(x.to_numpy(dtype=np.float64))[
                    -min(2, len(x)):
                ].mean()
            ),
        ),
    )
    return {
        "auroc": float(roc_auc_score(ent.label, ent.score)),
        "auprc": float(average_precision_score(ent.label, ent.score)),
    }


def extract(metrics: dict, run_dir: Path) -> dict:
    node = metrics["node_level"]
    entity = metrics["entity_level"].get("top2")
    if entity is None:
        predictions = run_dir / "predictions.parquet"
        if not predictions.exists():
            raise FileNotFoundError(
                f"{run_dir} has neither entity top-2 metrics nor predictions"
            )
        entity = entity_top2_from_predictions(predictions)
    return {
        "node_auc": node["auroc"],
        "node_ap": node["auprc"],
        "entity_auc": entity["auroc"],
        "entity_ap": entity["auprc"],
        "precision": metrics["precision"],
        "recall": metrics["recall"],
        "f1": metrics["f1"],
        "stage_recall": metrics.get("delay", {}).get("stage_recall"),
        "median_delay": metrics.get("delay", {}).get("median_delay"),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument(
        "--out", default="outputs/_baselines/ablation_3seed_summary.md"
    )
    ap.add_argument(
        "--csv", default="outputs/_baselines/ablation_3seed_summary.csv"
    )
    args = ap.parse_args()
    root = Path(args.root)
    rows = []
    for method in ("PORTENT", "Graph+Forecast", "NodeType"):
        for day in DAYS:
            for seed in SEEDS:
                path = metric_dir(root, method, day, seed) / "metrics.json"
                if not path.exists():
                    continue
                row = {
                    "method": method, "day": day, "seed": seed,
                    **extract(
                        json.loads(path.read_text(encoding="utf-8")),
                        path.parent,
                    ),
                }
                rows.append(row)
    df = pd.DataFrame(rows)
    if df.empty:
        raise SystemExit("no completed ablation metrics")
    summary = (
        df.groupby(["method", "day"], as_index=False)
        .agg(
            seeds=("seed", "nunique"),
            node_auc=("node_auc", "mean"),
            node_auc_sd=("node_auc", lambda x: x.std(ddof=1)),
            node_ap=("node_ap", "mean"),
            node_ap_sd=("node_ap", lambda x: x.std(ddof=1)),
            entity_auc=("entity_auc", "mean"),
            entity_auc_sd=("entity_auc", lambda x: x.std(ddof=1)),
            entity_ap=("entity_ap", "mean"),
            entity_ap_sd=("entity_ap", lambda x: x.std(ddof=1)),
            precision=("precision", "mean"),
            recall=("recall", "mean"),
            f1=("f1", "mean"),
        )
    )
    summary.to_csv(args.csv, index=False)
    lines = [
        "# PORTENT / Graph+Forecasting / NodeType",
        "",
        "| Method | Day | Seeds | Node AUC | Node AP | Entity top-2 AUC | "
        "Entity top-2 AP | P / R / F1 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for _, row in summary.iterrows():
        lines.append(
            f"| {row.method} | 4/{row.day} | {int(row.seeds)} | "
            f"{row.node_auc:.4f} ± {row.node_auc_sd:.4f} | "
            f"{row.node_ap:.4f} ± {row.node_ap_sd:.4f} | "
            f"{row.entity_auc:.4f} ± {row.entity_auc_sd:.4f} | "
            f"{row.entity_ap:.4f} ± {row.entity_ap_sd:.4f} | "
            f"{row.precision:.3f} / {row.recall:.3f} / {row.f1:.3f} |"
        )
    Path(args.out).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[ok] wrote {args.out} and {args.csv}")


if __name__ == "__main__":
    main()
