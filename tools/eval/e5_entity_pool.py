"""Entity-level pooled AUROC/AUPRC for E5 alpha variants (paper protocol)."""
import json

import numpy as np
import pandas as pd
from sklearn.metrics import auc, precision_recall_curve, roc_curve


VARIANTS = {
    "a05": {
        "CADETS": ["outputs/_smoke_cadets_e5_0516/cadets_e5_seed17_flashrt_rep",
                   "outputs/_smoke_cadets_e5/cadets_e5_seed17_flashrt_rep"],
        "THEIA": ["outputs/_smoke_theia_e5/theia_e5_seed17_flashrt_rep"],
        "CLEARSCOPE": ["outputs/_smoke_clearscope_e5/clearscope_e5_seed17_flashrt_rep"],
    },
    "a10": {
        "CADETS": ["outputs/_smoke_cadets_e5_0516_a10/cadets_e5_seed17_flashrt_rep",
                   "outputs/_smoke_cadets_e5_a10/cadets_e5_seed17_flashrt_rep"],
        "THEIA": ["outputs/_smoke_theia_e5_a10/theia_e5_seed17_flashrt_rep"],
        "CLEARSCOPE": ["outputs/_smoke_clearscope_e5_a10/clearscope_e5_seed17_flashrt_rep"],
    },
}


def main() -> None:
    for var, ds_runs in VARIANTS.items():
        print(f"== alpha={var} ==")
        for ds, runs in ds_runs.items():
            frames = []
            for r in runs:
                df = pd.read_parquet(f"{r}/predictions.parquet")
                frames.append(df)
            df = pd.concat(frames)
            g = df.groupby("entity").agg(
                score=("final_score", "max"), label=("label", "max")
            )
            y = g["label"].to_numpy(dtype=float)
            s = g["score"].to_numpy(dtype=float)
            fpr, tpr, _ = roc_curve(y, s)
            prec, rec, _ = precision_recall_curve(y, s)
            print(f"  {ds}: AUROC={auc(fpr, tpr):.4f} "
                  f"AUPRC={auc(rec, prec):.4f} n={len(y):,} n+={int(y.sum()):,}")


if __name__ == "__main__":
    main()
