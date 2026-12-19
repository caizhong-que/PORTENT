"""Entity-level (paper protocol) alpha sensitivity on E3 runs."""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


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


def au(y, s):
    try:
        return roc_auc_score(y, s)
    except ValueError:
        return float("nan")


def main() -> None:
    for ds, spec in DATASETS.items():
        for seed in ["17", "29", "41"]:
            frames = []
            for day in spec["days"]:
                d = spec["run_dir"].format(day=day)
                m = spec["metric_name"].format(seed=seed)
                df = pd.read_parquet(f"{d}/{m}/predictions.parquet")
                if "base_score" not in df.columns:
                    continue
                frames.append(df)
            if not frames:
                continue
            df = pd.concat(frames)
            g = df.groupby("entity").agg(
                fin=("final_score", "max"),
                base=("base_score", "max"),
                rcal=("rcal", "max"),
                label=("label", "max"),
            )
            y = (g["label"] >= 1).astype(int).to_numpy()
            fin = g["fin"].to_numpy(dtype=float)
            base = g["base"].to_numpy(dtype=float)
            rcal = g["rcal"].to_numpy(dtype=float)
            elig = ~np.isnan(rcal)
            best = None
            for a in np.arange(0.0, 1.01, 0.1):
                mix = np.where(elig, a * base + (1 - a) * rcal, base)
                v = au(y, mix)
                if best is None or v > best[1]:
                    best = (a, v)
            print(f"{ds} seed{seed}: entity AUROC final={au(y, fin):.4f} "
                  f"base={au(y, base):.4f} best_a={best[0]:.1f}({best[1]:.4f})")


if __name__ == "__main__":
    main()
