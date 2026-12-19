"""Decompose E5 smoke scores: base vs residual vs final (module flip check)."""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


RUNS = {
    "CADETS_0516": "outputs/_smoke_cadets_e5_0516/cadets_e5_seed17_flashrt_rep",
    "CADETS_0517": "outputs/_smoke_cadets_e5/cadets_e5_seed17_flashrt_rep",
    "CLEARSCOPE": "outputs/_smoke_clearscope_e5/clearscope_e5_seed17_flashrt_rep",
}


def auroc(y, s):
    try:
        return roc_auc_score(y, s)
    except ValueError:
        return float("nan")


def main() -> None:
    for name, d in RUNS.items():
        df = pd.read_parquet(f"{d}/predictions.parquet")
        y = df["label"].to_numpy(dtype=int)
        fin = df["final_score"].to_numpy(dtype=float)
        base = df["base_score"].to_numpy(dtype=float)
        rcal = df["rcal"].to_numpy(dtype=float)
        elig = ~np.isnan(rcal)
        print(f"== {name} ==")
        print(f"  AUROC final={auroc(y, fin):.4f} base={auroc(y, base):.4f} "
              f"eligible={elig.mean():.1%}")
        if elig.any():
            print(f"  [eligible] base={auroc(y[elig], base[elig]):.4f} "
                  f"residual={auroc(y[elig], rcal[elig]):.4f} "
                  f"final={auroc(y[elig], fin[elig]):.4f}")
        pos = y == 1
        for lab, mask in [("positive", pos), ("negative", ~pos)]:
            m = mask & elig
            if m.sum() > 1:
                c = np.corrcoef(base[m], rcal[m])[0, 1]
                print(f"  corr(base,residual) {lab}: {c:+.3f} (n={m.sum():,})")
        mix05 = np.where(elig, 0.5 * base + 0.5 * rcal, base)
        print(f"  alpha=0.5 (ineligible->base): {auroc(y, mix05):.4f}")
        best = None
        for a in np.arange(0.0, 1.01, 0.1):
            mix = np.where(elig, a * base + (1 - a) * rcal, base)
            au = auroc(y, mix)
            if best is None or au > best[1]:
                best = (a, au)
        print(f"  best alpha={best[0]:.1f} AUROC={best[1]:.4f}")


if __name__ == "__main__":
    main()
