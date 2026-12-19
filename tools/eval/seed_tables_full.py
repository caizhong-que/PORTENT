"""Recompute all E3 paper tables with three seeds (17/29/41).

Outputs, per dataset and seed: pooled node-level AUROC/AUPRC, operating
points at eta in {1e-4, 1e-3, 1e-2} (theta inverted from the checkpoint's
benign calibrator), and ADP (Bilot). Then mean +/- std across seeds, plus
the E3 macro of ADP/Precision/Recall/F1/MCC.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import statistics as st
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import auc, precision_recall_curve, roc_curve

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from compute_adp import adp_from_scores
from src.models.state import midrank_ecdf


SEEDS = ["17", "29", "41"]
ETAS = [1e-4, 1e-3, 1e-2]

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


def theta_from_calibrator(ckpt_path: Path, eta: float) -> float:
    """theta(eta) = Quantile_{1-eta} of Cal_D(benign finals).

    predictions.final_score is already the calibrated value, so the
    operating threshold is the quantile of the calibrated benign scores.
    """
    import torch
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cal = payload["final_cal"]
    if isinstance(cal, dict):
        sorted_vals = cal["sorted"]
    else:  # BenignCalibrator object
        sorted_vals = cal.sorted
    s = np.asarray(sorted(float(x) for x in sorted_vals), dtype=float)
    cal_vals = midrank_ecdf(s, s)
    return float(np.quantile(cal_vals, 1.0 - eta))


def load_day(day: str, run_dir: str, metric_name: str) -> pd.DataFrame:
    parquet = Path(run_dir) / f"{metric_name}/predictions.parquet"
    df = pd.read_parquet(parquet)
    g = df.groupby("entity").agg(
        score=("final_score", "max"), label=("label", "max")
    )
    return g


def roc_pr(y, s):
    if y.sum() == 0 or y.sum() == len(y):
        return float("nan"), float("nan")
    fpr, tpr, _ = roc_curve(y, s)
    prec, rec, _ = precision_recall_curve(y, s)
    return auc(fpr, tpr), auc(rec, prec)


def op_counts(y, s, theta):
    pred = s >= theta
    tp = int((pred & y.astype(bool)).sum())
    fp = int((pred & ~y.astype(bool)).sum())
    fn = int((~pred & y.astype(bool)).sum())
    tn = int((~pred & ~y.astype(bool)).sum())
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    den = ((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)) ** 0.5
    mcc = (tp * tn - fp * fn) / den if den else 0.0
    return {"tp": tp, "fp": fp, "tn": tn, "fn": fn,
            "precision": p, "recall": r, "f1": f1, "mcc": mcc}


def per_run_adp(run_dir: str, metric_name: str) -> float:
    df = pd.read_parquet(Path(run_dir) / f"{metric_name}/predictions.parquet")
    g = df.groupby("entity").agg(
        score=("final_score", "max"), label=("label", "max")
    )
    node2attacks = {i: (("a",) if lab == 1 else ()) for i, lab in
                    enumerate(g["label"].tolist())}
    return adp_from_scores(g["score"].to_numpy(), g["label"].to_numpy(),
                           node2attacks)


def ms(vals, nd=3):
    if not vals:
        return "n/a"
    return f"{st.mean(vals):.{nd}f}±{st.stdev(vals):.{nd}f}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/_seed_queue/seed_tables_full.json")
    args = ap.parse_args()

    report = {}
    for ds, spec in DATASETS.items():
        per_seed = {}
        for seed in SEEDS:
            frames = []
            adps = []
            day_ops = {f"eta{eta:g}": [] for eta in ETAS}
            for day in spec["days"]:
                run_dir = spec["run_dir"].format(day=day)
                metric_name = spec["metric_name"].format(seed=seed)
                g = load_day(day, run_dir, metric_name)
                frames.append(g)
                adps.append(per_run_adp(run_dir, metric_name))
                ckpt = Path(run_dir) / f"{metric_name}/checkpoints/checkpoint.pt"
                y_d = g["label"].to_numpy(dtype=float)
                s_d = g["score"].to_numpy(dtype=float)
                for eta in ETAS:
                    theta = theta_from_calibrator(ckpt, eta)
                    day_ops[f"eta{eta:g}"].append(op_counts(y_d, s_d, theta))
            pooled = pd.concat(frames)
            y_all = pooled["label"].to_numpy(dtype=float)
            s_all = pooled["score"].to_numpy(dtype=float)
            auroc, auprc = roc_pr(y_all, s_all)
            ops = {}
            for eta in ETAS:
                key = f"eta{eta:g}"
                tp = sum(o["tp"] for o in day_ops[key])
                fp = sum(o["fp"] for o in day_ops[key])
                tn = sum(o["tn"] for o in day_ops[key])
                fn = sum(o["fn"] for o in day_ops[key])
                p = tp / (tp + fp) if tp + fp else 0.0
                r = tp / (tp + fn) if tp + fn else 0.0
                f1 = 2 * p * r / (p + r) if p + r else 0.0
                den = ((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)) ** 0.5
                mcc = (tp * tn - fp * fn) / den if den else 0.0
                ops[key] = {"tp": tp, "fp": fp, "tn": tn, "fn": fn,
                            "precision": p, "recall": r, "f1": f1, "mcc": mcc}
            per_seed[seed] = {
                "auroc": auroc, "auprc": auprc,
                "adp": float(np.mean(adps)),
                "ops": ops,
                "n_positive": int(y_all.sum()),
            }
        report[ds] = per_seed
        print(f"\n== {ds} ==")
        for s in SEEDS:
            v = per_seed[s]
            print(f"  seed {s}: auroc={v['auroc']:.4f} auprc={v['auprc']:.4f} "
                  f"adp={v['adp']:.3f} n+={v['n_positive']}")
        for eta in ETAS:
            key = f"eta{eta:g}"
            print(f"  {key}: TP={ms([per_seed[s]['ops'][key]['tp'] for s in SEEDS],0)} "
                  f"FP={ms([per_seed[s]['ops'][key]['fp'] for s in SEEDS],0)} "
                  f"P={ms([per_seed[s]['ops'][key]['precision'] for s in SEEDS])} "
                  f"R={ms([per_seed[s]['ops'][key]['recall'] for s in SEEDS])} "
                  f"F1={ms([per_seed[s]['ops'][key]['f1'] for s in SEEDS])} "
                  f"MCC={ms([per_seed[s]['ops'][key]['mcc'] for s in SEEDS])}")

    print("\n== E3 macro (mean over CADETS/THEIA/CLEARSCOPE per seed) ==")
    for s in SEEDS:
        adp = np.mean([report[d][s]["adp"] for d in DATASETS])
        f1 = np.mean([report[d][s]["ops"]["eta0.001"]["f1"] for d in DATASETS])
        prec = np.mean([report[d][s]["ops"]["eta0.001"]["precision"] for d in DATASETS])
        rec = np.mean([report[d][s]["ops"]["eta0.001"]["recall"] for d in DATASETS])
        mcc = np.mean([report[d][s]["ops"]["eta0.001"]["mcc"] for d in DATASETS])
        print(f"  seed {s}: ADP={adp:.3f} P={prec:.3f} R={rec:.3f} "
              f"F1={f1:.3f} MCC={mcc:.3f}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
