"""Reviewer 1: isolate Seq/Graph increments over SC and SC+write-execute."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.analysis.behavior_state_attribution import (
    DAYS,
    SEEDS,
    partition_range,
    select_partition,
    with_labels,
)
from tools.eval.calibration_variants import entity_top2
from src.models.state import midrank_ecdf
from src.models.semantic_state import (
    COMPONENT_NAMES as SEMANTIC_COMPONENTS,
    CUMULATIVE_COMPONENT_NAMES as CUMULATIVE_COMPONENTS,
)


J = 20
DISABLED = tuple(f"__disabled_{i:02d}" for i in range(1, 6))
SC = tuple(SEMANTIC_COMPONENTS) + tuple(CUMULATIVE_COMPONENTS)
SEQ = ("rel", "ctr", "time")
GRAPH = ("graph",)
WE = ("cum_write_exec_events",)


def evidence(raw: pd.DataFrame, ref: pd.DataFrame, components: tuple[str, ...]) -> np.ndarray:
    total = np.zeros(len(raw), dtype=float)
    for component in components + DISABLED:
        if component not in raw or component not in ref:
            continue
        z = midrank_ecdf(
            ref[component].to_numpy(dtype=float),
            raw[component].to_numpy(dtype=float),
        )
        q = 2.0 * np.minimum(z, 1.0 - z)
        total += np.where(
            np.isfinite(q),
            -np.log(np.maximum(q, 1e-12)),
            0.0,
        )
    return total / J


def metrics(raw: pd.DataFrame, scores: np.ndarray, theta: float) -> dict:
    y = raw.label.to_numpy(dtype=int)
    pred = scores > theta
    tp = int((pred & (y == 1)).sum())
    fp = int((pred & (y == 0)).sum())
    fn = int(((~pred) & (y == 1)).sum())
    ent = entity_top2(raw.assign(score=scores), "score")
    return {
        "node_auc": float(roc_auc_score(y, scores)),
        "node_ap": float(average_precision_score(y, scores)),
        "entity_auc": float(roc_auc_score(ent.label, ent.score)),
        "entity_ap": float(average_precision_score(ent.label, ent.score)),
        "precision": tp / max(1, tp + fp),
        "recall": tp / max(1, tp + fn),
        "f1": 2 * tp / max(1, 2 * tp + fp + fn),
    }


def bootstrap_ci(values: np.ndarray, draws: int, seed: int) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    means = np.empty(draws, dtype=float)
    for i in range(draws):
        means[i] = rng.choice(values, size=len(values), replace=True).mean()
    return float(means.mean()), float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root", default="outputs/_behavior_state_attribution"
    )
    parser.add_argument("--config-dir", default="configs/_review_p0")
    parser.add_argument(
        "--transition-dir",
        default="outputs/_midrank_rerun/staging_features",
    )
    parser.add_argument(
        "--out",
        default="outputs/_midrank_rerun/review1_branch_increment",
    )
    parser.add_argument("--bootstrap-draws", type=int, default=1000)
    args = parser.parse_args()

    output = ROOT / args.out
    output.mkdir(parents=True, exist_ok=True)
    variants = {
        "SC": SC,
        "SC+Seq": SC + SEQ,
        "SC+Graph": SC + GRAPH,
        "SC+Seq+Graph": SC + SEQ + GRAPH,
        "SC+WE": SC + WE,
        "SC+WE+Seq": SC + WE + SEQ,
        "SC+WE+Graph": SC + WE + GRAPH,
        "SC+WE+Seq+Graph": SC + WE + SEQ + GRAPH,
    }
    detail = []

    for day in DAYS:
        comp_start, comp_stop = partition_range(day, "comp_cal", ROOT / args.config_dir)
        score_start, score_stop = partition_range(day, "score_cal", ROOT / args.config_dir)
        transition = pd.read_parquet(
            ROOT / args.transition_dir / f"cadets_day{day}_transition_features.parquet",
            columns=["entity", "window_idx", "cum_write_exec_events"],
        )
        transition["entity"] = transition.entity.astype(str).str.upper()
        for seed in SEEDS:
            prefix = ROOT / args.root / "raw" / f"day{day}_seed{seed}_superset"
            benign = pd.read_parquet(Path(str(prefix) + "_benign.parquet"))
            test = pd.read_parquet(Path(str(prefix) + "_test.parquet"))
            pred = pd.read_parquet(
                ROOT / args.root / "frozen" / f"day{day}" / f"seed{seed}"
                / "frozen" / "predictions.parquet"
            )
            for frame in (benign, test, pred):
                frame["entity"] = frame.entity.astype(str).str.upper()
            keys = ["entity", "window_idx"]
            benign = benign.merge(transition, on=keys, how="left")
            test = test.merge(transition, on=keys, how="left")
            benign["cum_write_exec_events"] = benign[
                "cum_write_exec_events"
            ].fillna(0.0)
            test["cum_write_exec_events"] = test[
                "cum_write_exec_events"
            ].fillna(0.0)
            ref = select_partition(benign, comp_start, comp_stop)
            threshold_ref = select_partition(benign, score_start, score_stop)
            raw = with_labels(test, pred)

            for name, components in variants.items():
                scores = evidence(raw, ref, components)
                threshold_scores = evidence(threshold_ref, ref, components)
                theta = float(np.quantile(threshold_scores, 0.999))
                detail.append({
                    "day": day,
                    "seed": seed,
                    "variant": name,
                    **metrics(raw, scores, theta),
                })

    detail_frame = pd.DataFrame(detail)
    detail_frame.to_csv(output / "detail.csv", index=False)
    summary = (
        detail_frame.groupby(["day", "variant"], as_index=False)
        .agg(
            node_ap=("node_ap", "mean"),
            node_ap_sd=("node_ap", "std"),
            entity_ap=("entity_ap", "mean"),
            entity_ap_sd=("entity_ap", "std"),
            f1=("f1", "mean"),
        )
        .sort_values(["day", "variant"])
    )
    summary.to_csv(output / "summary.csv", index=False)

    delta_rows = []
    for base_name in ("SC", "SC+WE"):
        base_rows = detail_frame[detail_frame.variant.eq(base_name)].set_index(
            ["day", "seed"]
        )
        prefix = base_name + "+"
        for variant in variants:
            if not variant.startswith(prefix):
                continue
            rows = detail_frame[detail_frame.variant.eq(variant)].set_index(
                ["day", "seed"]
            )
            for pair in base_rows.index:
                delta_rows.append({
                    "baseline": base_name,
                    "variant": variant,
                    "day": pair[0],
                    "seed": pair[1],
                    "delta_node_ap": rows.loc[pair, "node_ap"] - base_rows.loc[pair, "node_ap"],
                    "delta_entity_ap": rows.loc[pair, "entity_ap"] - base_rows.loc[pair, "entity_ap"],
                    "delta_f1": rows.loc[pair, "f1"] - base_rows.loc[pair, "f1"],
                })
    delta = pd.DataFrame(delta_rows)
    delta.to_csv(output / "paired_deltas.csv", index=False)

    boot_rows = []
    for (baseline, variant), group in delta.groupby(["baseline", "variant"]):
        row = {
            "baseline": baseline,
            "variant": variant,
            "n_pairs": len(group),
            "bootstrap_draws": args.bootstrap_draws,
        }
        for metric in ("node_ap", "entity_ap", "f1"):
            values = group[f"delta_{metric}"].to_numpy(dtype=float)
            mean, low, high = bootstrap_ci(
                values,
                args.bootstrap_draws,
                seed=9100 + len(boot_rows),
            )
            row[f"delta_{metric}_mean"] = mean
            row[f"delta_{metric}_ci_low"] = low
            row[f"delta_{metric}_ci_high"] = high
            row[f"delta_{metric}_positive_pairs"] = int((values > 0).sum())
        boot_rows.append(row)
    boot = pd.DataFrame(boot_rows)
    boot.to_csv(output / "paired_bootstrap_1000.csv", index=False)

    lines = [
        "# Reviewer 1: incremental contribution of sequence and graph prediction",
        "",
        "All scores use mid-rank calibration, fixed J=20, the same frozen "
        "Seq+Graph checkpoint, and the same comp_cal/score_cal partitions.",
        "",
        "| Day | Variant | Node AP | Entity AP | F1 |",
        "|---|---|---:|---:|---:|",
    ]
    for row in summary.itertuples(index=False):
        lines.append(
            f"| {row.day} | {row.variant} | {row.node_ap:.4f} | "
            f"{row.entity_ap:.4f} | {row.f1:.4f} |"
        )
    lines.extend([
        "",
        "## Paired deltas",
        "",
        "| Baseline | Variant | ΔNode AP [95% CI] | ΔEntity AP [95% CI] | ΔF1 [95% CI] |",
        "|---|---|---:|---:|---:|",
    ])
    for row in boot.itertuples(index=False):
        lines.append(
            f"| {row.baseline} | {row.variant} | "
            f"{row.delta_node_ap_mean:+.4f} [{row.delta_node_ap_ci_low:+.4f}, {row.delta_node_ap_ci_high:+.4f}] | "
            f"{row.delta_entity_ap_mean:+.4f} [{row.delta_entity_ap_ci_low:+.4f}, {row.delta_entity_ap_ci_high:+.4f}] | "
            f"{row.delta_f1_mean:+.4f} [{row.delta_f1_ci_low:+.4f}, {row.delta_f1_ci_high:+.4f}] |"
        )
    (output / "review1_sc_branch_increment.md").write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )
    print(boot.round(4).to_string(index=False))
    print(f"[ok] wrote {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
