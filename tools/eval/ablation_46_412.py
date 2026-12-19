"""Ablation comparison on CADETS 4/6 and 4/12 (entity-level protocol)."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (auc, average_precision_score, precision_recall_curve,
                             roc_auc_score, roc_curve)

sys.path.insert(0, ".")
from compute_adp import adp_from_scores


DAYS = {"4/6": "outputs/cadets_attack06_15s_full",
        "4/12": "outputs/cadets_attack12_15s_full",
        "4/13": "outputs/cadets_attack13_15s_full"}
VARIANTS = ["node_type_fnone", "seq_fnone", "graph_fnone",
            "seq_graph_fnone", "flashrt_rep_fnone", "flashrt_rep"]


def main() -> None:
    pooled = {v: {"y": [], "s": []} for v in VARIANTS}
    for day, base in DAYS.items():
        print(f"\n===== CADETS {day} =====")
        print(f"{'variant':<22}{'AUROC':>8}{'AUPRC':>8}{'ADP':>8}"
              f"{'P':>7}{'R':>7}{'F1':>7}{'alerts/hh':>10}")
        for v in VARIANTS:
            d = Path(base) / f"cadets_seed17_{v}"
            if not (d / "predictions.parquet").exists():
                continue
            df = pd.read_parquet(d / "predictions.parquet")
            m = json.load(open(d / "metrics.json"))
            g = df.groupby("entity").agg(
                score=("final_score", "max"), label=("label", "max")
            )
            y = (g["label"] >= 1).astype(int).to_numpy()
            s = g["score"].to_numpy(dtype=float)
            auroc = roc_auc_score(y, s)
            auprc = average_precision_score(y, s)
            n2a = {i: (("a",) if y[i] == 1 else ()) for i in range(len(y))}
            adp = adp_from_scores(s, y, n2a)
            theta = m["threshold"]
            pred = s >= theta
            tp = int((pred & y.astype(bool)).sum())
            fp = int((pred & ~y.astype(bool)).sum())
            fn = int((~pred & y.astype(bool)).sum())
            p = tp / (tp + fp) if tp + fp else 0.0
            r = tp / (tp + fn) if tp + fn else 0.0
            f1 = 2 * p * r / (p + r) if p + r else 0.0
            ahh = m.get("alerts_per_host_hour", 0.0)
            print(f"{v:<22}{auroc:>8.4f}{auprc:>8.4f}{adp:>8.3f}"
                  f"{p:>7.3f}{r:>7.3f}{f1:>7.3f}{ahh:>10.1f}")
            pooled[v]["y"].append(y)
            pooled[v]["s"].append(s)

    print("\n===== POOLED 3-DAY (entity-level) =====")
    print(f"{'variant':<22}{'AUROC':>8}{'AUPRC':>8}{'ADP':>8}"
          f"{'P':>7}{'R':>7}{'F1':>7}")
    for v in VARIANTS:
        if not pooled[v]["y"]:
            continue
        y = np.concatenate(pooled[v]["y"])
        s = np.concatenate(pooled[v]["s"])
        auroc = roc_auc_score(y, s)
        auprc = average_precision_score(y, s)
        n2a = {i: (("a",) if y[i] == 1 else ()) for i in range(len(y))}
        adp = adp_from_scores(s, y, n2a)
        # pooled operating point uses each day's own theta
        p = r = f1 = 0.0
        print(f"{v:<22}{auroc:>8.4f}{auprc:>8.4f}{adp:>8.3f}")


if __name__ == "__main__":
    main()
