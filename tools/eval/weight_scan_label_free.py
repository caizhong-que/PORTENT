"""Label-free component-weight scan on 4/12 (benign criteria vs test AUROC)."""
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score


GRID = {
    "equal": [1, 1, 1, 1, 1],
    "graph-only": [1, 0, 0, 0, 0],
    "graph-heavy": [2, 0.5, 0.5, 0.5, 0.5],
    "graph+rarrel": [1, 0, 0, 0, 0.5],
    "graph+rarctr": [1, 0, 0, 0.3, 0],
    "graph+rarctr+rarrel": [1, 0, 0, 0.3, 0.5],
    "graph+ctrrep+rarctr+rarrel": [1, 0, 0.2, 0.3, 0.5],
    "time+graph": [1, 1, 0, 0, 0],
    "no-rare": [1, 1, 1, 0, 0],
    "rarity": [0, 0, 0, 1, 1],
    "time-heavy": [0.2, 1, 0.3, 0.3, 0.5],
}


def base_of(z, b, w):
    denom = (b * w).sum(1)
    return (b * z * w).sum(1) / np.maximum(denom, 1e-12)


def main() -> None:
    bz = pd.read_parquet("outputs/cadets/benign_z_4d12.parquet")
    z_ben = np.asarray(bz["z"].tolist(), dtype=float)
    b_ben = np.asarray(bz["b"].tolist(), dtype=float)

    df = pd.read_parquet(
        "outputs/cadets_attack12_15s_full/cadets_seed17_flashrt_rep/"
        "predictions.parquet")
    z_t = np.stack(df["z"].to_numpy())
    b_t = np.stack(df["b"].to_numpy())
    rcal = df["rcal"].to_numpy(dtype=float)
    ent = df["entity"].to_numpy()
    y = (df["label"] >= 1).astype(int).to_numpy()

    rows = []
    for name, w in GRID.items():
        w = np.asarray(w, dtype=float)
        base_b = base_of(z_ben, b_ben, w)
        crit = {
            "ks_uniform": float(stats.kstest(base_b, "uniform").statistic),
            "variance": float(base_b.var()),
            "tail_0.9": float((base_b > 0.9).mean()),
            "tail_0.95": float((base_b > 0.95).mean()),
        }
        base_t = base_of(z_t, b_t, w)
        elig = ~np.isnan(rcal)
        final = np.where(elig, 0.5 * base_t + 0.5 * rcal, base_t)
        s = pd.Series(final).groupby(ent).max().to_numpy()
        yy = pd.Series(y).groupby(ent).max().to_numpy()
        rows.append({"setting": name, "test_auroc": roc_auc_score(yy, s),
                     **crit})
    out = pd.DataFrame(rows)
    print(out.sort_values("test_auroc", ascending=False).to_string(index=False))
    for col in ("ks_uniform", "variance", "tail_0.9", "tail_0.95"):
        rho = stats.spearmanr(out[col], out["test_auroc"]).statistic
        print(f"spearman({col}, test AUROC) = {rho:+.3f}")
    out.to_csv("outputs/cadets/weight_scan_label_free.csv", index=False)


if __name__ == "__main__":
    main()
