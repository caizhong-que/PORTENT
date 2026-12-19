"""Summarize the controlled three-day, three-seed six-branch ablation."""
from __future__ import annotations

import json
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from compute_adp import adp_from_scores


BRANCHES = (
    "nodetype", "seq", "graph", "seq_graph",
    "seq_graph_context", "full",
)
METRICS = (
    "node_auc", "node_ap", "entity_auc", "entity_ap",
    "tp", "fp", "fn", "precision", "recall", "f1", "adp",
)


def _one(path: Path, day: str, branch: str, seed: int) -> dict:
    data = json.loads((path / "metrics.json").read_text(encoding="utf-8"))
    node = data["node_level"]
    entity = data["entity_level"]["top2"]
    predictions = pd.read_parquet(
        path / "predictions.parquet",
        columns=["final_score", "prediction", "label"],
    )
    labels = predictions["label"].to_numpy()
    predicted = predictions["prediction"].to_numpy(dtype=np.int8)
    tp = int(((predicted == 1) & (labels == 1)).sum())
    fp = int(((predicted == 1) & (labels == 0)).sum())
    fn = int(((predicted == 0) & (labels == 1)).sum())
    node2attacks = {
        i: {0} for i in range(len(labels)) if labels[i] == 1
    }
    adp = adp_from_scores(
        predictions["final_score"].to_numpy(), labels, node2attacks
    )
    return {
        "day": day,
        "branch": branch,
        "seed": seed,
        "node_auc": node["auroc"],
        "node_ap": node["auprc"],
        "entity_auc": entity["auroc"],
        "entity_ap": entity["auprc"],
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": tp / max(1, tp + fp),
        "recall": tp / max(1, tp + fn),
        "f1": 2 * tp / max(1, 2 * tp + fp + fn),
        "adp": adp,
    }


def _mean_sd(frame: pd.DataFrame) -> pd.DataFrame:
    grouped = frame.groupby(["day", "branch"], as_index=False)
    mean = grouped[list(METRICS)].mean()
    mean["n_seeds"] = grouped.size()["size"].to_numpy()
    # Table operating points are computed from mean counts, not by
    # separately averaging three seed-level ratios.
    mean["precision"] = mean["tp"] / (mean["tp"] + mean["fp"]).clip(lower=1)
    mean["recall"] = mean["tp"] / (mean["tp"] + mean["fn"]).clip(lower=1)
    mean["f1"] = (
        2 * mean["tp"]
        / (2 * mean["tp"] + mean["fp"] + mean["fn"]).clip(lower=1)
    )
    sd = grouped[list(METRICS)].std(ddof=1).rename(
        columns={name: f"{name}_sd" for name in METRICS}
    )
    return mean.merge(sd, on=["day", "branch"], how="left")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--run-root",
        default="outputs/_review_queue/runs/p0_sixway",
    )
    parser.add_argument(
        "--run-subdir",
        default="",
        help="Optional run-name subdirectory under each day/branch/seed.",
    )
    parser.add_argument(
        "--out-prefix",
        default="outputs/_review_queue/analysis/sixway_ablation",
    )
    args = parser.parse_args()
    rows = []
    for day in ("06", "12", "13"):
        for branch in BRANCHES:
            for seed in (17, 29, 41):
                path = (
                    ROOT
                    / args.run_root
                    / f"day{day}"
                    / branch
                    / f"seed{seed}"
                )
                if args.run_subdir:
                    path = path / args.run_subdir
                rows.append(_one(path, day, branch, seed))
    detail = pd.DataFrame(rows)
    summary = _mean_sd(detail)

    baseline = detail[detail.branch.eq("seq_graph")][
        ["day", "seed", "node_ap", "entity_ap", "f1", "adp"]
    ].rename(columns={
        name: f"seq_graph_{name}"
        for name in ("node_ap", "entity_ap", "f1", "adp")
    })
    paired = detail.merge(baseline, on=["day", "seed"], how="left")
    for name in ("node_ap", "entity_ap", "f1", "adp"):
        paired[f"delta_{name}"] = paired[name] - paired[
            f"seq_graph_{name}"
        ]
    delta_columns = [
        f"delta_{name}"
        for name in ("node_ap", "entity_ap", "f1", "adp")
    ]
    overall = paired.groupby("branch", as_index=False)[delta_columns].mean()
    out = ROOT / args.out_prefix
    out.parent.mkdir(parents=True, exist_ok=True)
    detail.to_csv(out.with_name(out.name + "_detail.csv"), index=False)
    summary.to_csv(out.with_name(out.name + "_summary.csv"), index=False)
    paired.to_csv(out.with_name(out.name + "_paired.csv"), index=False)
    overall.to_csv(out.with_name(out.name + "_delta.csv"), index=False)

    lines = [
        "# Six-branch ablation (CADETS E3)",
        "",
        "Values are mean ± sample SD over seeds 17/29/41. "
        "ADP treats each daily attack as one stage.",
        "",
        "| Day | Branch | Seeds | Node AUC | Node AP | Entity AUC | "
        "Entity AP | Mean TP/FP/FN | P / R / F1 | ADP |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary.itertuples():
        lines.append(
            f"| {row.day} | {row.branch} | {row.n_seeds} | "
            f"{row.node_auc:.4f} ± {row.node_auc_sd:.4f} | "
            f"{row.node_ap:.4f} ± {row.node_ap_sd:.4f} | "
            f"{row.entity_auc:.4f} ± {row.entity_auc_sd:.4f} | "
            f"{row.entity_ap:.4f} ± {row.entity_ap_sd:.4f} | "
            f"{row.tp:.1f} / {row.fp:.1f} / {row.fn:.1f} | "
            f"{row.precision:.3f} / {row.recall:.3f} / "
            f"{row.f1:.3f} ± {row.f1_sd:.3f} | "
            f"{row.adp:.4f} ± {row.adp_sd:.4f} |"
        )
    lines.extend([
        "",
        "## Paired deltas relative to Seq+Graph",
        "",
        "| Branch | Δ Node AP | Δ Entity AP | Δ F1 | Δ ADP |",
        "|---|---:|---:|---:|---:|",
    ])
    for row in overall.itertuples():
        lines.append(
            f"| {row.branch} | {row.delta_node_ap:+.4f} | "
            f"{row.delta_entity_ap:+.4f} | {row.delta_f1:+.4f} | "
            f"{row.delta_adp:+.4f} |"
        )
    out.with_suffix(".md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    print(f"[ok] wrote {out.with_suffix('.md')} and CSV artifacts")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
