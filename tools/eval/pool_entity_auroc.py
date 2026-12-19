"""Pool several run dirs at entity level (max score/label per entity per run).

Usage:
  python tools/eval/pool_entity_auroc.py <label> <run_dir> [run_dir ...]
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def main() -> None:
    label = sys.argv[1]
    dirs = [Path(a) for a in sys.argv[2:]]
    frames = []
    for d in dirs:
        df = pd.read_parquet(d / "predictions.parquet")
        g = df.groupby("entity").agg(score=("final_score", "max"),
                                     label=("label", "max")).reset_index()
        g["src"] = d.parent.name
        frames.append(g)
    pooled = pd.concat(frames, ignore_index=True)
    y = pooled["label"].to_numpy(dtype=float)
    s = pooled["score"].to_numpy(dtype=float)
    auroc = float(roc_auc_score(y, s)) if y.sum() and y.sum() < len(y) else float("nan")
    print(f"{label:18s} pooled AUROC={auroc:.4f}  instances={len(pooled)}  "
          f"positive={int(y.sum())}  per-src=" +
          ", ".join(f"{k}={v:.4f}" for k, v in
                    pooled.groupby("src").apply(
                        lambda g: float(roc_auc_score(g["label"], g["score"]))
                        if g["label"].sum() and g["label"].sum() < len(g) else float("nan"))
                    .items()))


if __name__ == "__main__":
    main()
