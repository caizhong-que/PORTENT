"""Offline re-weighting of base components and alpha (label-free analysis).

The saved predictions contain the calibrated per-component state z, the
availability mask b, and the calibrated residual rcal, so A^base and the
final score can be recomputed for any component weights w and mixture
alpha without re-running the model:

    base(v,t) = sum_j b_j z_j w_j / sum_j b_j w_j
    final     = alpha*base + (1-alpha)*rcal   (eligible nodes; else base)

We evaluate node-level AUROC (s_v = max_t final, label_v = max_t label)
across a grid of (w, alpha) to find settings where the combined model
does not regress below its best single component. No test labels are
used to choose the grid; this is a diagnostic sweep.

Usage:
  python tools/eval/reweight_scores.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


SEQ_GRAPH = [
    ("equal", [1.0, 1.0, 1.0, 1.0]),
    ("graph-only", [0.0, 0.0, 0.0, 1.0]),
    ("seq-only", [1.0, 1.0, 1.0, 0.0]),
    ("graph+rel", [1.0, 0.0, 0.0, 1.0]),
    ("graph+ctr", [0.0, 1.0, 0.0, 1.0]),
    ("graph+time", [0.0, 0.0, 1.0, 1.0]),
    ("graph-heavy-0.5", [0.5, 0.5, 0.5, 1.0]),
    ("graph-heavy-0.25", [0.25, 0.25, 0.25, 1.0]),
    ("graph-heavy-2x", [2.0, 2.0, 2.0, 1.0]),
    ("seq-heavy-2x", [1.0, 1.0, 1.0, 2.0]),
]

REP_ALPHAS = [0.3, 0.5, 0.7, 1.0]
REP_WEIGHTS = [
    ("equal", [1.0, 1.0, 1.0, 1.0, 1.0]),
    ("graph-only", [1.0, 0.0, 0.0, 0.0, 0.0]),
    ("graph-heavy-0.5", [1.0, 0.5, 0.5, 0.5, 0.5]),
    ("graph-heavy-0.25", [1.0, 0.25, 0.25, 0.25, 0.25]),
    ("graph-heavy-2x", [2.0, 1.0, 1.0, 1.0, 1.0]),
    ("time+graph", [1.0, 1.0, 0.0, 0.0, 0.0]),
    ("no-rare", [1.0, 1.0, 1.0, 0.0, 0.0]),
]


def node_auroc(df: pd.DataFrame, w: np.ndarray, alpha: float | None) -> float:
    z = np.asarray(df["z"].tolist(), dtype=float)
    b = np.asarray(df["b"].tolist(), dtype=float)
    denom = (b * w).sum(axis=1)
    base = (b * z * w).sum(axis=1) / np.maximum(denom, 1e-12)
    if alpha is None:
        final = base
    else:
        rcal = df["rcal"].to_numpy(dtype=float)
        eligible = ~np.isnan(rcal)
        final = np.where(eligible, alpha * base + (1.0 - alpha) * rcal, base)
    g = pd.DataFrame({"e": df["entity"], "s": final,
                      "y": df["label"].to_numpy(dtype=float)})
    g = g.groupby("e").agg(s=("s", "max"), y=("y", "max"))
    y = g["y"].to_numpy()
    if y.sum() == 0 or y.sum() == len(y):
        return float("nan")
    return float(roc_auc_score(y, g["s"].to_numpy()))


def main() -> None:
    out = {"seq_graph_4d12": {}, "flashrt_rep": {}}
    sg = "outputs/cadets_attack12_15s_full/cadets_seed17_seq_graph_fnone/predictions.parquet"
    df_sg = pd.read_parquet(sg)
    for name, w in SEQ_GRAPH:
        out["seq_graph_4d12"][name] = round(node_auroc(df_sg, np.array(w), None), 4)
        print(f"[seq_graph 4/12] {name:16s} AUROC={out['seq_graph_4d12'][name]}")

    rep_dirs = {
        "cadets_12": "outputs/cadets_attack12_15s_full/"
                     "cadets_seed17_flashrt_rep/predictions.parquet",
        "theia_firefox": "outputs/theia_firefox_15s/"
                         "theia_seed17_flashrt_rep/predictions.parquet",
        "theia_browser": "outputs/theia_browser_15s/"
                         "theia_seed17_flashrt_rep/predictions.parquet",
        "clearscope": "outputs/clearscope_e3/"
                      "clearscope_seed17_flashrt_rep/predictions.parquet",
    }
    loaded = {}
    for name, p in rep_dirs.items():
        df = pd.read_parquet(p)
        if "z" in df.columns:
            loaded[name] = df
        else:
            print(f"[flashrt_rep] skip {name}: predictions lack z column")
    for wname, w in REP_WEIGHTS:
        for a in REP_ALPHAS:
            per_day = {name: round(node_auroc(df, np.array(w), a), 4)
                       for name, df in loaded.items()}
            vals = [v for v in per_day.values() if v == v]
            mean = round(float(np.mean(vals)), 4) if vals else float("nan")
            key = f"{wname}/alpha={a}"
            out["flashrt_rep"][key] = {"per_stream": per_day, "mean": mean}
            print(f"[flashrt_rep] {key:28s} AUROC={per_day} mean={mean}")

    dst = Path("outputs/cadets/reweight_sweep.json")
    json.dump(out, open(dst, "w", encoding="utf-8"), indent=1)
    print(f"[saved] {dst}")


if __name__ == "__main__":
    main()
