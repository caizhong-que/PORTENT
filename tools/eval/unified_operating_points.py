"""Unified node-level operating points for the paper tables.

Single source of truth for:
  * Table "confusion_representative" (PORTENT TP/FP at eta=1e-3)
  * Table "threshold_sensitivity" (the eta=1e-3 row)
  * Table "ablation_objectives" (node-level Precision/Recall/F1)
  * Table "ablation_forecast" (node-level Precision/Recall/F1 over 3 days)

Node-level protocol: s_v = max_t A_{t,v} over the day's test span,
label_v = max_t label, and the operating threshold theta is the
benign-calibrated quantile stored in each run's metrics.json. A node is
counted once per test day; pooled counts therefore sum node-day units
(CADETS 8+43+24=75, THEIA 58+61=119, CLEARSCOPE 41), which is disclosed
in the paper's dataset-statistics table.

Usage:
  python tools/eval/unified_operating_points.py
      [--out outputs/cadets/unified_operating_points.json]
"""
from __future__ import annotations

import argparse
import json
import statistics as st
from pathlib import Path

import pandas as pd


DAYS = ["06", "12", "13"]
MAIN_RUNS = {
    "cadets_06": f"outputs/cadets_attack06_15s_full/cadets_seed17_flashrt_rep",
    "cadets_12": f"outputs/cadets_attack12_15s_full/cadets_seed17_flashrt_rep",
    "cadets_13": f"outputs/cadets_attack13_15s_full/cadets_seed17_flashrt_rep",
    "theia_firefox": "outputs/theia_firefox_15s/theia_seed17_flashrt_rep",
    "theia_browser": "outputs/theia_browser_15s/theia_seed17_flashrt_rep",
    "clearscope": "outputs/clearscope_e3/clearscope_seed17_flashrt_rep",
}
ABLATION_12 = {
    "NodeType": "node_type_fnone",
    "Seq": "seq_fnone",
    "Graph": "graph_fnone",
    "Seq+Graph": "seq_graph_fnone",
    "Unmasked-Graph": "unmasked_graph_fnone",
    "PORTENT": "flashrt_rep",
}
FORECAST = {
    "PORTENT": "flashrt_rep",
    "NoForecast": "flashrt_rep_fnone",
    "LSTM": "flashrt_rep_flstm",
    "NoMask": "flashrt_rep_nomask",
    "Euclidean": "flashrt_rep_reuclidean",
    "Uncentered": "flashrt_rep_runcentered_mahalanobis",
    "CurrentState": "flashrt_rep_fcurrent_state",
}


def node_op(pred_path: Path | str, theta: float) -> dict:
    df = pd.read_parquet(pred_path)
    g = df.groupby("entity").agg(score=("final_score", "max"),
                                 label=("label", "max"))
    y = g["label"].to_numpy(dtype=float)
    s = g["score"].to_numpy(dtype=float)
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
            "precision": p, "recall": r, "f1": f1, "mcc": mcc,
            "n": int(len(y)), "n_positive": int(y.sum()), "theta": theta}


def run_op(run_dir: str) -> dict:
    m = json.load(open(Path(run_dir) / "metrics.json", encoding="utf-8"))
    return node_op(Path(run_dir) / "predictions.parquet", m["threshold"])


def merged(ops: list[dict]) -> dict:
    tp = sum(o["tp"] for o in ops)
    fp = sum(o["fp"] for o in ops)
    tn = sum(o["tn"] for o in ops)
    fn = sum(o["fn"] for o in ops)
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    den = ((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)) ** 0.5
    mcc = (tp * tn - fp * fn) / den if den else 0.0
    return {"tp": tp, "fp": fp, "tn": tn, "fn": fn,
            "precision": p, "recall": r, "f1": f1, "mcc": mcc,
            "n": sum(o["n"] for o in ops),
            "n_positive": sum(o["n_positive"] for o in ops)}


def ms(val: list[float]) -> dict:
    return {"mean": float(st.mean(val)),
            "std": float(st.stdev(val)) if len(val) > 1 else 0.0}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/cadets/unified_operating_points.json")
    args = ap.parse_args()

    per_run = {name: run_op(d) for name, d in MAIN_RUNS.items()}
    pooled = {
        "cadets": merged([per_run["cadets_06"], per_run["cadets_12"],
                          per_run["cadets_13"]]),
        "theia": merged([per_run["theia_firefox"], per_run["theia_browser"]]),
        "clearscope": per_run["clearscope"],
    }

    ablation = {}
    for label, run in ABLATION_12.items():
        ablation[label] = run_op(
            f"outputs/cadets_attack12_15s_full/cadets_seed17_{run}")

    forecast = {}
    for label, run in FORECAST.items():
        rows = [run_op(f"outputs/cadets_attack{d}_15s_full/cadets_seed17_{run}")
                for d in DAYS]
        forecast[label] = {
            "per_day": rows,
            "precision": ms([r["precision"] for r in rows]),
            "recall": ms([r["recall"] for r in rows]),
            "f1": ms([r["f1"] for r in rows]),
            "mcc": ms([r["mcc"] for r in rows]),
        }

    out = {
        "note": ("Node-level max aggregation over each day's test span; "
                 "theta is the benign-calibrated quantile at eta=1e-3 "
                 "stored in each run's metrics.json; positives are counted "
                 "per node-day (CADETS 75, THEIA 119, CLEARSCOPE 41)."),
        "per_run": per_run,
        "pooled": pooled,
        "ablation_4d12": ablation,
        "forecast_3day": forecast,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(args.out, "w", encoding="utf-8"), indent=1)

    print("== pooled (eta=1e-3, node-level) ==")
    for name, o in pooled.items():
        print(f"{name:10s} TP={o['tp']:3d} FP={o['fp']:4d} "
              f"P={o['precision']:.3f} R={o['recall']:.3f} "
              f"F1={o['f1']:.3f} MCC={o['mcc']:.3f} pos={o['n_positive']}")
    print("\n== ablation 4/12 (node-level) ==")
    for label, o in ablation.items():
        print(f"{label:14s} TP={o['tp']:2d} FP={o['fp']:2d} "
              f"P={o['precision']:.3f} R={o['recall']:.3f} "
              f"F1={o['f1']:.3f} MCC={o['mcc']:.3f}")
    print("\n== forecast 3-day mean+/-std (node-level) ==")
    for label, o in forecast.items():
        print(f"{label:12s} P={o['precision']['mean']:.3f}+-{o['precision']['std']:.3f} "
              f"R={o['recall']['mean']:.3f}+-{o['recall']['std']:.3f} "
              f"F1={o['f1']['mean']:.3f}+-{o['f1']['std']:.3f} "
              f"MCC={o['mcc']['mean']:.3f}+-{o['mcc']['std']:.3f}")
    print(f"\n[saved] {args.out}")


if __name__ == "__main__":
    main()
