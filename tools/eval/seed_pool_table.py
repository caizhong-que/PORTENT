"""Pool per-day/attack node-level results across seeds for the paper tables.

For every (dataset, seed) the per-day predictions.parquet files are read,
aggregated to one row per entity per day (max score, max label), pooled
across the dataset's attack days, and evaluated at the benign-calibrated
theta of each day plus threshold-free AUROC/AUPRC. The final report prints
mean +/- std over seeds 17/29/41 per dataset.

Usage:
  python tools/eval/seed_pool_table.py [--eta 0.001]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import auc, precision_recall_curve, roc_curve


SEEDS = ["17", "29", "41"]

DATASETS = {
    "CADETS": {
        "days": ["06", "12", "13"],
        "run_dir": "outputs/cadets_attack{day}_15s_full",
        "metric_name": "cadets_seed{seed}_flashrt_rep",
    },
    "THEIA": {
        "days": ["firefox", "browser"],
        "run_dir": "outputs/theia_{day}_15s",
        "metric_name": "theia_seed{seed}_flashrt_rep",
    },
    "CLEARSCOPE": {
        "days": ["e3"],
        "run_dir": "outputs/clearscope_e3",
        "metric_name": "clearscope_seed{seed}_flashrt_rep",
    },
}


def load_day(day: str, run_dir: str, metric_name: str) -> tuple[pd.DataFrame, float]:
    parquet = Path(run_dir) / f"{metric_name}/predictions.parquet"
    metrics = json.load(open(Path(run_dir) / f"{metric_name}/metrics.json"))
    theta = float(metrics["threshold"])
    df = pd.read_parquet(parquet)
    g = df.groupby("entity").agg(
        score=("final_score", "max"), label=("label", "max")
    )
    return g, theta


def roc_pr(y, s):
    if y.sum() == 0 or y.sum() == len(y):
        return float("nan"), float("nan")
    fpr, tpr, _ = roc_curve(y, s)
    prec, rec, _ = precision_recall_curve(y, s)
    return auc(fpr, tpr), auc(rec, prec)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eta", type=float, default=1e-3)
    ap.add_argument("--out", default="outputs/_seed_queue/seed_pool_table.json")
    args = ap.parse_args()

    report = {}
    for ds, spec in DATASETS.items():
        per_seed = {}
        for seed in SEEDS:
            frames = []
            tp = fp = fn = 0
            for day in spec["days"]:
                run_dir = spec["run_dir"].format(day=day)
                metric_name = spec["metric_name"].format(seed=seed)
                g, theta = load_day(day, run_dir, metric_name)
                pred = (g["score"] >= theta).to_numpy()
                y = g["label"].to_numpy()
                tp += int((pred & (y == 1)).sum())
                fp += int((pred & (y == 0)).sum())
                fn += int((~pred & (y == 1)).sum())
                frames.append(g)
            pooled = pd.concat(frames)
            y_all = pooled["label"].to_numpy(dtype=float)
            s_all = pooled["score"].to_numpy(dtype=float)
            auroc, auprc = roc_pr(y_all, s_all)
            n_pos = int(y_all.sum())
            prec = tp / (tp + fp) if tp + fp else 0.0
            rec = tp / (tp + fn) if tp + fn else 0.0
            f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
            tn = len(y_all) - n_pos - fp
            den = ((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)) ** 0.5
            mcc = (tp * tn - fp * fn) / den if den else 0.0
            per_seed[seed] = {
                "auroc": auroc, "auprc": auprc,
                "tp": tp, "fp": fp, "tn": tn, "fn": fn,
                "precision": prec, "recall": rec, "f1": f1, "mcc": mcc,
                "n_instances": len(y_all), "n_positive": n_pos,
            }

        def mstd(key, nd=4):
            vals = [per_seed[s][key] for s in SEEDS]
            return f"{np.mean(vals):.{nd}f} +/- {np.std(vals):.{nd}f}"

        report[ds] = {"per_seed": per_seed, "mean_std": {
            k: mstd(k) for k in
            ("auroc", "auprc", "precision", "recall", "f1", "mcc")
        }}
        print(f"\n== {ds} (eta={args.eta}) ==")
        for s in SEEDS:
            v = per_seed[s]
            print(f"  seed {s}: auroc={v['auroc']:.4f} auprc={v['auprc']:.4f} "
                  f"TP={v['tp']} FP={v['fp']} FN={v['fn']} "
                  f"P={v['precision']:.3f} R={v['recall']:.3f} "
                  f"F1={v['f1']:.3f} MCC={v['mcc']:.3f} n+={v['n_positive']}")
        for k, v in report[ds]["mean_std"].items():
            print(f"  {k}: {v}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
