"""Entity-level operating point at correctly-sized alert budgets.

`multi_level_metrics` passes one `theta` - calibrated on the **benign
node-window** score distribution - to every level. At the entity level the
score is a *sum over the entity's windows*, a quantity one to two orders of
magnitude larger than a single window score, so the node-window threshold
flags ~1,700 entities on CADETS 4/12 for 21 true positives (P=0.012, R=0.488).

This script shows what the operating point looks like when the cut is placed in
entity units instead: rank entities by the aggregate, walk the budget, and
report P/R/F1. It is a *payoff estimate* for per-level calibration, not the
calibration itself - the real theta must come from the benign partitions, which
is what `_fit_final_calibration` will do.

Usage:
  python tools/eval/entity_operating.py
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


def _prf(y: np.ndarray, score: np.ndarray, n_alerts: int) -> dict:
    n_alerts = int(min(max(n_alerts, 1), len(score)))
    cut = np.partition(score, -n_alerts)[-n_alerts]
    pred = (score >= cut).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    p = tp / max(1, tp + fp)
    r = tp / max(1, tp + fn)
    f1 = 2 * p * r / max(1e-12, p + r)
    return {"alerts": int(pred.sum()), "tp": tp, "fp": fp, "fn": fn,
            "precision": round(p, 4), "recall": round(r, 4),
            "f1": round(f1, 4)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run",
                    default="outputs/agg12_mean/cadets_seed17_flashrt_rep")
    ap.add_argument("--out", default="outputs/_audit/entity_operating.json")
    args = ap.parse_args()

    df = pd.read_parquet(Path(args.run) / "predictions.parquet",
                         columns=["window_idx", "host", "entity",
                                  "final_score", "label"])
    g = df.groupby("entity").agg(score=("final_score", "sum"),
                                 n_windows=("window_idx", "count"),
                                 first_w=("window_idx", "min"),
                                 last_w=("window_idx", "max"),
                                 label=("label", "max"))
    y = (g["label"] >= 1).astype(int).to_numpy()
    s = g["score"].to_numpy(dtype=float)
    n_pos = int(y.sum())
    prev = n_pos / len(y)
    base = {
        "entities": int(len(g)), "positives": n_pos,
        "prevalence": round(float(prev), 6),
        "auroc": round(float(roc_auc_score(y, s)), 4),
        "auprc": round(float(average_precision_score(y, s)), 4),
        "auprc_over_prevalence": round(float(average_precision_score(y, s) / prev), 1),
    }
    print(f"[run] {args.run}")
    print(f"[entities] {base['entities']:,} entities, {n_pos} positives, "
          f"prevalence {prev * 100:.4f}%")
    print(f"[ranking] AUROC {base['auroc']}  AUPRC {base['auprc']} "
          f"({base['auprc_over_prevalence']}x prevalence)")

    # The shipped row: the node-window theta applied to the entity sum.
    m = json.loads((Path(args.run) / "metrics.json").read_text("utf-8"))
    theta = m["threshold"]
    shipped = _prf(y, s, int((s > theta).sum()))
    print(f"[shipped] theta={theta:.6f} on the entity sum -> {shipped}")

    budgets = [10, 25, 43, 100, 300, 1000, 2000]
    curve = {b: _prf(y, s, b) for b in budgets}
    print(f"{'budget':>8} {'P':>7} {'R':>7} {'F1':>7}   TP")
    for b, v in curve.items():
        print(f"{b:>8} {v['precision']:>7.3f} {v['recall']:>7.3f} "
              f"{v['f1']:>7.3f}   {v['tp']}")

    payload = {"run": args.run, "summary": base,
               "shipped_node_window_theta_on_entity_sum": shipped,
               "budget_curve": curve}
    Path(args.out).write_text(json.dumps(payload, indent=1), encoding="utf-8")
    print(f"[saved] {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
