"""Benign-only weight-selection criteria vs test node-level AUROC.

For every candidate component-weight vector used in the re-weight sweep,
compute three label-free criteria on benign node-windows from
dump_benign_z.py and compare their rankings against the test node-level
AUROC ranking (from reweight_sweep.json). The question answered: can any
benign-only criterion select a mixture that generalizes, or is the
mixture unavoidably a configuration choice?

Usage:
  python tools/eval/select_weights_benign.py
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy import stats


def criteria(z: np.ndarray, b: np.ndarray, w: np.ndarray) -> dict:
    denom = (b * w).sum(axis=1)
    base = (b * z * w).sum(axis=1) / np.maximum(denom, 1e-12)
    return {
        "ks_uniform": float(stats.kstest(base, "uniform").statistic),
        "variance": float(base.var()),
        "tail_0.9": float((base > 0.9).mean()),
        "tail_0.95": float((base > 0.95).mean()),
    }


def main() -> None:
    df = pd.read_parquet("outputs/cadets/benign_z_4d12.parquet")
    z = np.asarray(df["z"].tolist(), dtype=float)
    b = np.asarray(df["b"].tolist(), dtype=float)
    sweep = json.load(open("outputs/cadets/reweight_sweep.json",
                           encoding="utf-8"))
    rep = sweep["flashrt_rep"]

    rows = []
    for key, entry in rep.items():
        wname, alpha_s = key.rsplit("/alpha=", 1)
        alpha = float(alpha_s)
        w = np.array({
            "equal": [1, 1, 1, 1, 1],
            "graph-only": [1, 0, 0, 0, 0],
            "graph-heavy-0.5": [1, 0.5, 0.5, 0.5, 0.5],
            "graph-heavy-0.25": [1, 0.25, 0.25, 0.25, 0.25],
            "graph-heavy-2x": [2, 1, 1, 1, 1],
            "time+graph": [1, 1, 0, 0, 0],
            "no-rare": [1, 1, 1, 0, 0],
        }[wname], dtype=float)
        cr = criteria(z, b, w)
        rows.append({
            "setting": key,
            "test_auroc_cadets12": entry["per_stream"]["cadets_12"],
            **cr,
        })
    out = pd.DataFrame(rows)
    print(out.sort_values("test_auroc_cadets12", ascending=False)
          .to_string(index=False))
    for col in ("ks_uniform", "variance", "tail_0.9", "tail_0.95"):
        rho = stats.spearmanr(out[col], out["test_auroc_cadets12"]).statistic
        print(f"spearman(criterion={col}, test AUROC) = {rho:+.3f}")
    out.to_csv("outputs/cadets/benign_selection.csv", index=False)
    print("[saved] outputs/cadets/benign_selection.csv")


if __name__ == "__main__":
    main()
