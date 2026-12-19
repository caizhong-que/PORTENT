"""Pool three CADETS days (4/6, 4/12, 4/13) at entity-day level.

For each day and variant, group node-window predictions by entity
(score=max(final_score), label=max(label)) and pool the three days,
then report entity-day AUROC (the pooled entity-level protocol used for
the ablation narrative in the manuscript).

Usage:
  python tools/eval/pool_days_entity_auroc.py <variant1> [variant2 ...]
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


DAYS = ["06", "12", "13"]


def pool_variant(out_root: Path, variant: str) -> dict:
    frames = []
    for day in DAYS:
        d = out_root / f"cadets_attack{day}_15s_full"
        sub = d / f"cadets_seed17_{variant}"
        if not (sub / "predictions.parquet").exists():
            return {"variant": variant, "error": f"missing {sub}"}
        df = pd.read_parquet(sub / "predictions.parquet")
        g = df.groupby("entity").agg(score=("final_score", "max"),
                                     label=("label", "max")).reset_index()
        g["day"] = day
        frames.append(g)
    pooled = pd.concat(frames, ignore_index=True)
    y = pooled["label"].to_numpy(dtype=float)
    s = pooled["score"].to_numpy(dtype=float)
    auroc = float(roc_auc_score(y, s)) if y.sum() and y.sum() < len(y) else float("nan")
    return {
        "variant": variant,
        "entity_days": int(len(pooled)),
        "positive": int(y.sum()),
        "auroc": round(auroc, 4),
        "per_day_auroc": {
            day: round(float(roc_auc_score(
                pooled.loc[pooled["day"] == day, "label"].astype(float),
                pooled.loc[pooled["day"] == day, "score"])), 4)
            for day in DAYS
            if pooled.loc[pooled["day"] == day, "label"].sum()
        },
    }


def main() -> None:
    out_root = Path("outputs")
    variants = sys.argv[1:] or [
        "flashrt_rep", "flashrt_rep_fnone",
        "graph_fnone", "seq_fnone", "seq_graph_fnone",
        "unmasked_graph_fnone", "node_type_fnone",
    ]
    rows = [pool_variant(out_root, v) for v in variants]
    for r in rows:
        if "error" in r:
            print(f"{r['variant']:24s}  {r['error']}")
        else:
            print(f"{r['variant']:24s}  AUROC={r['auroc']:.4f}  "
                  f"entity-days={r['entity_days']}  pos={r['positive']}  "
                  f"per-day={r['per_day_auroc']}")


if __name__ == "__main__":
    main()
