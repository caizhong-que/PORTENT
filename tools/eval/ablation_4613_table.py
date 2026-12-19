"""Three-day (4/6, 4/12, 4/13) CADETS ablation numbers for Table 5.

Per variant computes, for each day: entity-max AUROC, single-stage ADP
(same step-curve integral as tools/eval/adp_multistage.py), entity
operating point at the day's own theta, and node-level alerts per
host-hour.  Reports pooled AUROC, mean+/-std across days for
ADP/P/R/F1, and pooled alerts per host-hour.

Usage:
  python tools/eval/ablation_4613_table.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from compute_adp import adp_from_scores


DAYS = ["06", "12", "13"]
VARIANTS = {
    "NodeType": "node_type_fnone",
    "Seq": "seq_fnone",
    "Graph": "graph_fnone",
    "Seq+Graph": "seq_graph_fnone",
    "Unmasked-Graph": "unmasked_graph_fnone",
    "PORTENT": "flashrt_rep",
}
ROOT = Path("outputs")


def day_metrics(variant: str, day: str) -> dict:
    d = ROOT / f"cadets_attack{day}_15s_full" / f"cadets_seed17_{variant}"
    df = pd.read_parquet(d / "predictions.parquet")
    m = json.load(open(d / "metrics.json", encoding="utf-8"))
    theta = float(m["threshold"])
    g = df.groupby("entity").agg(score=("final_score", "max"),
                                 label=("label", "max"))
    y = g["label"].to_numpy(dtype=float)
    s = g["score"].to_numpy(dtype=float)
    auroc = float(roc_auc_score(y, s)) if y.sum() and y.sum() < len(y) else float("nan")
    pr = (s >= theta).astype(int)
    tp = int(((pr == 1) & (y == 1)).sum())
    fp = int(((pr == 1) & (y == 0)).sum())
    fn = int(((pr == 0) & (y == 1)).sum())
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    node2attacks = {i: (("a",) if lab == 1 else ()) for i, lab in
                    enumerate(y.astype(int).tolist())}
    return {"auroc": auroc, "adp": adp_from_scores(s, y, node2attacks), "tp": tp,
            "fp": fp, "fn": fn, "p": p, "r": r, "f1": f1,
            "alerts_hh": float(m.get("alerts_per_host_hour", 0.0))}


def ms(xs):
    a = np.asarray(xs, dtype=float)
    return f"{a.mean():.3f}$\\pm${a.std(ddof=1):.3f}" if len(a) > 1 \
        else f"{a.mean():.3f}"


def main() -> None:
    print(f"{'Variant':16s} {'AUROC':>7s} {'ADP':>12s} {'Prec':>12s} "
          f"{'Rec':>12s} {'F1':>12s} {'Alerts/hh':>9s}   per-day AUROC / ADP")
    for name, variant in VARIANTS.items():
        rows = [day_metrics(variant, day) for day in DAYS]
        pooled_auroc = np.mean([r["auroc"] for r in rows]) if False else None
        # pooled AUROC: concat entity-max rows across days
        frames = []
        for day in DAYS:
            d = ROOT / f"cadets_attack{day}_15s_full" / f"cadets_seed17_{variant}"
            df = pd.read_parquet(d / "predictions.parquet")
            g = df.groupby("entity").agg(score=("final_score", "max"),
                                         label=("label", "max")).reset_index()
            g["day"] = day
            frames.append(g)
        pooled = pd.concat(frames, ignore_index=True)
        y = pooled["label"].to_numpy(dtype=float)
        s = pooled["score"].to_numpy(dtype=float)
        pa = float(roc_auc_score(y, s)) if y.sum() and y.sum() < len(y) else float("nan")
        tp = sum(r["tp"] for r in rows)
        fp = sum(r["fp"] for r in rows)
        fn = sum(r["fn"] for r in rows)
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * p * r / (p + r) if p + r else 0.0
        ahh = np.mean([r["alerts_hh"] for r in rows])
        print(f"{name:16s} {pa:7.3f} {ms([r['adp'] for r in rows]):>12s} "
              f"{ms([r['p'] for r in rows]):>12s} {ms([r['r'] for r in rows]):>12s} "
              f"{ms([r['f1'] for r in rows]):>12s} {ahh:9.1f}   "
              f"{rows[0]['auroc']:.3f}/{rows[1]['auroc']:.3f}/{rows[2]['auroc']:.3f} "
              f"| {rows[0]['adp']:.3f}/{rows[1]['adp']:.3f}/{rows[2]['adp']:.3f}")


if __name__ == "__main__":
    main()
