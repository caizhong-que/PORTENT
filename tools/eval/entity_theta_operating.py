"""Entity-level (per-entity max score) operating point at the node theta.

Computes the SW-protocol operating point used in the paper tables: for each
entity take max(final_score) and max(label) over the run's test span, then
apply theta (eta-quantile of benign final scores, taken from metrics.json).
Prints TP/FP/TN/FN/P/R/F1 and the top positive-entity scores for a quick
check of how close they are to the threshold.

Usage:
  python tools/eval/entity_theta_operating.py <output_dir>/<dataset>_seed17_flashrt_rep
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def main() -> None:
    run_dir = Path(sys.argv[1])
    pred = pd.read_parquet(run_dir / "predictions.parquet")
    m = json.load(open(run_dir / "metrics.json", encoding="utf-8"))
    theta = float(m["threshold"])
    eta = m.get("eta")

    g = pred.groupby("entity").agg(score=("final_score", "max"),
                                   label=("label", "max"))
    y = g["label"].to_numpy(dtype=float)
    s = g["score"].to_numpy(dtype=float)
    preds = (s > theta).astype(int)
    tp = int(((preds == 1) & (y == 1)).sum())
    fp = int(((preds == 1) & (y == 0)).sum())
    fn = int(((preds == 0) & (y == 1)).sum())
    tn = int(((preds == 0) & (y == 0)).sum())
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    auroc = float(roc_auc_score(y, s)) if y.sum() and y.sum() < len(y) else float("nan")

    pos = g[g["label"] > 0].sort_values("score", ascending=False)
    top = pos.head(15)[["score"]].round(5)
    n_above = int((s > theta).sum())

    print(f"run_dir      : {run_dir}")
    print(f"theta        : {theta:.6f}  (eta={eta})")
    print(f"entities     : {len(g)}  positive={int(y.sum())}")
    print(f"entity AUROC : {auroc:.4f}")
    print(f"TP={tp} FP={fp} TN={tn} FN={fn}  "
          f"P={p:.4f} R={r:.4f} F1={f1:.4f}  alerts={n_above}")
    print("top positive-entity scores:")
    print(top.to_string())


if __name__ == "__main__":
    main()
