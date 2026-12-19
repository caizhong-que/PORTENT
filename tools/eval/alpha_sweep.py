"""Post-hoc non-zero forecast-weight sweep on saved PORTENT predictions."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


DAYS = ("06", "12", "13")
SEEDS = (17, 29, 41)
ALPHAS = (0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0)


def entity_top2(frame: pd.DataFrame, score: np.ndarray) -> pd.DataFrame:
    cur = frame[["entity", "label"]].copy()
    cur["score"] = score
    return cur.groupby("entity").agg(
        label=("label", "max"),
        score=(
            "score",
            lambda x: float(
                np.sort(x.to_numpy(dtype=float))[-min(2, len(x)):].mean()
            ),
        ),
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument(
        "--out", default="outputs/_baselines/forecast_alpha_sweep"
    )
    args = ap.parse_args()
    root = Path(args.root)
    rows = []
    for day in DAYS:
        for seed in SEEDS:
            path = (
                root / "outputs" / f"v4_{day}"
                / f"cadets_seed{seed}_flashrt_rep/predictions.parquet"
            )
            frame = pd.read_parquet(
                path,
                columns=["entity", "label", "base_score", "rcal"],
            )
            base = frame.base_score.to_numpy(dtype=float)
            rcal = frame.rcal.to_numpy(dtype=float)
            eligible = np.isfinite(rcal)
            label = frame.label.to_numpy(dtype=int)
            for alpha in ALPHAS:
                score = base.copy()
                score[eligible] = (
                    alpha * base[eligible]
                    + (1.0 - alpha) * rcal[eligible]
                )
                ent = entity_top2(frame, score)
                rows.append({
                    "day": day,
                    "seed": seed,
                    "alpha": alpha,
                    "node_auc": float(roc_auc_score(label, score)),
                    "node_ap": float(average_precision_score(label, score)),
                    "entity_auc": float(roc_auc_score(ent.label, ent.score)),
                    "entity_ap": float(
                        average_precision_score(ent.label, ent.score)
                    ),
                    "top100_positive": int(
                        label[np.argsort(-score)[:100]].sum()
                    ),
                })
    detail = pd.DataFrame(rows)
    out = root / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    detail.to_csv(out.with_suffix(".csv"), index=False)
    summary = detail.groupby(["day", "alpha"], as_index=False).agg(
        node_auc=("node_auc", "mean"),
        node_auc_sd=("node_auc", lambda x: x.std(ddof=1)),
        node_ap=("node_ap", "mean"),
        node_ap_sd=("node_ap", lambda x: x.std(ddof=1)),
        entity_auc=("entity_auc", "mean"),
        entity_auc_sd=("entity_auc", lambda x: x.std(ddof=1)),
        entity_ap=("entity_ap", "mean"),
        entity_ap_sd=("entity_ap", lambda x: x.std(ddof=1)),
        top100_positive=("top100_positive", "mean"),
    )
    summary.to_csv(out.with_name(out.stem + "_summary.csv"), index=False)
    lines = [
        "# Forecast-weight sweep",
        "",
        "| Day | Alpha | Node AUC | Node AP | Entity AUC | Entity AP | Top-100 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for _, r in summary.iterrows():
        lines.append(
            f"| 4/{r.day} | {r.alpha:.2f} | "
            f"{r.node_auc:.4f}±{r.node_auc_sd:.4f} | "
            f"{r.node_ap:.4f}±{r.node_ap_sd:.4f} | "
            f"{r.entity_auc:.4f}±{r.entity_auc_sd:.4f} | "
            f"{r.entity_ap:.4f}±{r.entity_ap_sd:.4f} | "
            f"{r.top100_positive:.1f} |"
        )
    out.with_suffix(".md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    print("\n".join(lines))
    print(f"[ok] wrote {out.with_suffix('.md')}")


if __name__ == "__main__":
    main()
