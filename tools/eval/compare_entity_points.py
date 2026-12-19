"""Compact entity-level operating points for a list of run dirs.

Usage:
  python tools/eval/compare_entity_points.py <run_dir> [run_dir ...]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def one(run_dir: Path) -> dict:
    pred = pd.read_parquet(run_dir / "predictions.parquet")
    m = json.load(open(run_dir / "metrics.json", encoding="utf-8"))
    theta = float(m["threshold"])
    g = pred.groupby("entity").agg(score=("final_score", "max"),
                                   label=("label", "max"))
    y = g["label"].to_numpy(dtype=float)
    s = g["score"].to_numpy(dtype=float)
    pr = (s > theta).astype(int)
    tp = int(((pr == 1) & (y == 1)).sum())
    fp = int(((pr == 1) & (y == 0)).sum())
    fn = int(((pr == 0) & (y == 1)).sum())
    auroc = float(roc_auc_score(y, s)) if y.sum() and y.sum() < len(y) else float("nan")
    return {"name": run_dir.name, "auroc": auroc, "tp": tp, "fp": fp,
            "fn": fn, "theta": theta, "n_pos": int(y.sum())}


def main() -> None:
    print(f"{'run':44s} {'AUROC':>7s} {'TP':>3s} {'FP':>4s} {'FN':>3s} {'theta':>9s}")
    for arg in sys.argv[1:]:
        r = one(Path(arg))
        print(f"{r['name']:44s} {r['auroc']:7.4f} {r['tp']:3d} {r['fp']:4d} "
              f"{r['fn']:3d} {r['theta']:9.6f}")


if __name__ == "__main__":
    main()
