"""Incremental contribution of sequence and graph prediction under SC."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.analysis.behavior_state_attribution import (
    DAYS,
    SEEDS,
    partition_range,
    score_variant,
    select_partition,
    with_labels,
)
from src.models.semantic_state import (
    COMPONENT_NAMES as SEMANTIC_COMPONENTS,
    CUMULATIVE_COMPONENT_NAMES as CUMULATIVE_COMPONENTS,
)


SEQ = ("rel", "ctr", "time")
GRAPH = ("graph",)
SC = tuple(SEMANTIC_COMPONENTS) + tuple(CUMULATIVE_COMPONENTS)
PRODUCTION_P20 = (
    "graph",
    "time",
    "ctr_repeat",
    "rar_ctr",
    "rar_rel",
    *SEMANTIC_COMPONENTS,
    *CUMULATIVE_COMPONENTS,
)

DISABLED = tuple(f"__disabled_slot_{i:02d}" for i in range(1, 6))


def fixed_j(components: tuple[str, ...], disabled: int) -> tuple[str, ...]:
    """Fill a J=20 scoring vector with explicitly unavailable slots."""
    return tuple(components) + DISABLED[:disabled]


VARIANTS = {
    "SC": fixed_j(SC, 5),
    "SC+Seq": fixed_j(SC + SEQ, 2),
    "SC+Graph": fixed_j(SC + GRAPH, 4),
    "SC+Seq+Graph": fixed_j(SC + SEQ + GRAPH, 1),
    "Production-Full": tuple(PRODUCTION_P20),
}


def bootstrap_mean_ci(
    values: np.ndarray,
    draws: int,
    seed: int,
) -> tuple[float, float, float]:
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = np.empty(draws, dtype=float)
    for i in range(draws):
        means[i] = rng.choice(values, size=len(values), replace=True).mean()
    return (
        float(means.mean()),
        float(np.quantile(means, 0.025)),
        float(np.quantile(means, 0.975)),
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root",
        default="outputs/analysis/behavior_state_attribution",
    )
    parser.add_argument(
        "--config-dir",
        default="configs/cadets_e3",
    )
    parser.add_argument(
        "--out",
        default="outputs/analysis/prediction_branch_increment",
    )
    parser.add_argument("--bootstrap-draws", type=int, default=1000)
    args = parser.parse_args()

    root = ROOT / args.root
    config_dir = ROOT / args.config_dir
    output = ROOT / args.out
    output.mkdir(parents=True, exist_ok=True)

    detail_rows: list[dict] = []
    delta_rows: list[dict] = []
    availability_rows: list[dict] = []

    for day in DAYS:
        comp_start, comp_stop = partition_range(day, "comp_cal", config_dir)
        sc_start, sc_stop = partition_range(day, "score_cal", config_dir)
        for seed in SEEDS:
            prefix = root / "raw" / f"day{day}_seed{seed}_superset"
            benign = pd.read_parquet(Path(str(prefix) + "_benign.parquet"))
            test = pd.read_parquet(Path(str(prefix) + "_test.parquet"))
            frozen = (
                root / "frozen" / f"day{day}" / f"seed{seed}" / "frozen"
            )
            predictions = pd.read_parquet(frozen / "predictions.parquet")
            ref = select_partition(benign, comp_start, comp_stop)
            threshold_ref = select_partition(benign, sc_start, sc_stop)
            raw = with_labels(test, predictions)

            metrics = {}
            for name, components in VARIANTS.items():
                result = score_variant(raw, ref, threshold_ref, components)
                metrics[name] = result
                active = sum(c in raw.columns for c in components)
                missing = sum(c not in raw.columns for c in components)
                detail_rows.append({
                    "day": day,
                    "seed": seed,
                    "variant": name,
                    "J": len(components),
                    "active_components": active,
                    "masked_components": missing,
                    "node_auc": result["node_auc"],
                    "node_ap": result["node_ap"],
                    "entity_auc": result["entity_auc"],
                    "entity_ap": result["entity_ap"],
                    "precision": result["precision"],
                    "recall": result["recall"],
                    "f1": result["f1"],
                    "theta": result["theta"],
                })

            base = metrics["SC"]
            for name in ("SC+Seq", "SC+Graph", "SC+Seq+Graph"):
                result = metrics[name]
                delta_rows.append({
                    "day": day,
                    "seed": seed,
                    "variant": name,
                    "delta_node_ap": result["node_ap"] - base["node_ap"],
                    "delta_entity_ap": (
                        result["entity_ap"] - base["entity_ap"]
                    ),
                    "delta_f1": result["f1"] - base["f1"],
                })

            for component in sorted(
                set(SC + SEQ + GRAPH + PRODUCTION_P20)
            ):
                availability_rows.append({
                    "day": day,
                    "seed": seed,
                    "component": component,
                    "finite_fraction": (
                        float(np.isfinite(
                            raw[component].to_numpy(dtype=float)
                        ).mean())
                        if component in raw.columns else 0.0
                    ),
                })

    detail = pd.DataFrame(detail_rows)
    deltas = pd.DataFrame(delta_rows)
    detail.to_csv(output / "increment_detail.csv", index=False)
    deltas.to_csv(output / "increment_deltas.csv", index=False)

    summary = (
        detail.groupby(["day", "variant"], as_index=False)
        .agg(
            node_auc=("node_auc", "mean"),
            node_auc_sd=("node_auc", "std"),
            node_ap=("node_ap", "mean"),
            node_ap_sd=("node_ap", "std"),
            entity_auc=("entity_auc", "mean"),
            entity_auc_sd=("entity_auc", "std"),
            entity_ap=("entity_ap", "mean"),
            entity_ap_sd=("entity_ap", "std"),
            f1=("f1", "mean"),
            f1_sd=("f1", "std"),
        )
        .sort_values(["day", "variant"])
    )
    summary.to_csv(output / "increment_summary.csv", index=False)

    bootstrap_rows = []
    for variant, group in deltas.groupby("variant"):
        row = {
            "baseline": "SC",
            "variant": variant,
            "n_pairs": len(group),
            "bootstrap_draws": args.bootstrap_draws,
        }
        for metric in ("node_ap", "entity_ap", "f1"):
            values = group[f"delta_{metric}"].to_numpy(dtype=float)
            mean, low, high = bootstrap_mean_ci(
                values,
                draws=args.bootstrap_draws,
                seed=1700 + sorted(VARIANTS).index(variant),
            )
            row[f"delta_{metric}_observed_mean"] = float(values.mean())
            row[f"delta_{metric}_bootstrap_mean"] = mean
            row[f"delta_{metric}_ci_low"] = low
            row[f"delta_{metric}_ci_high"] = high
            row[f"delta_{metric}_positive_pairs"] = int((values > 0).sum())
        bootstrap_rows.append(row)
    bootstrap = pd.DataFrame(bootstrap_rows)
    bootstrap.to_csv(
        output / "increment_paired_bootstrap_1000.csv",
        index=False,
    )

    # Explicit component manifest for the experiment and the production state.
    definitions = {
        "rel": ("Sequence", "relation prediction error"),
        "ctr": ("Sequence", "counterpart-type prediction error"),
        "time": ("Sequence / interaction", "inter-event timing prediction error"),
        "graph": ("Graph", "target-edge-excluded graph prediction error"),
        "ctr_repeat": (
            "Interaction summary",
            "counterpart repetition in the current window",
        ),
        "rar_ctr": (
            "Interaction summary",
            "counterpart rarity in the benign reference",
        ),
        "rar_rel": (
            "Interaction summary",
            "relation rarity in the benign reference",
        ),
        "path_rarity_mean": (
            "Semantic",
            "mean benign rarity of object-path classes",
        ),
        "path_rarity_max": (
            "Semantic",
            "maximum benign rarity of object-path classes",
        ),
        "loader_hits": (
            "Semantic",
            "loader-related object accesses",
        ),
        "cred_hits": (
            "Semantic",
            "credential-related object accesses",
        ),
        "staging_writes": (
            "Semantic",
            "writes into staging paths",
        ),
        "net_remote": (
            "Semantic",
            "remote network activity",
        ),
        "exec_rarity": (
            "Semantic",
            "rarity of the executable image",
        ),
        "failure_rate": (
            "Semantic",
            "share of failed system calls",
        ),
        "family_repeat": (
            "Semantic",
            "parent-family repetition",
        ),
        "cum_n_events": (
            "Cumulative",
            "prior event count for the entity",
        ),
        "cum_windows_seen": (
            "Cumulative",
            "number of prior windows containing the entity",
        ),
        "cum_loader_rate": (
            "Cumulative",
            "prior loader-access rate",
        ),
        "cum_cred_rate": (
            "Cumulative",
            "prior credential-access rate",
        ),
        "cum_staging_rate": (
            "Cumulative",
            "prior staging-write rate",
        ),
        "cum_net_rate": (
            "Cumulative",
            "prior remote-network rate",
        ),
    }
    avail = pd.DataFrame(availability_rows)
    availability = (
        avail.groupby("component", as_index=False)
        .agg(
            mean_finite_fraction=("finite_fraction", "mean"),
            min_finite_fraction=("finite_fraction", "min"),
            max_finite_fraction=("finite_fraction", "max"),
        )
    )
    manifest_rows = []
    for component, (module, description) in definitions.items():
        row = availability[availability.component.eq(component)]
        manifest_rows.append({
            "component": component,
            "module": module,
            "definition": description,
            "in_SC": component in SC,
            "in_SC_plus_seq": component in SC + SEQ,
            "in_SC_plus_graph": component in SC + GRAPH,
            "in_SC_plus_seq_graph": component in SC + SEQ + GRAPH,
            "in_production_full": component in PRODUCTION_P20,
            "mean_finite_fraction": (
                float(row.mean_finite_fraction.iloc[0])
                if not row.empty else 0.0
            ),
            "min_finite_fraction": (
                float(row.min_finite_fraction.iloc[0])
                if not row.empty else 0.0
            ),
            "max_finite_fraction": (
                float(row.max_finite_fraction.iloc[0])
                if not row.empty else 0.0
            ),
        })
    manifest = pd.DataFrame(manifest_rows)
    manifest.to_csv(output / "component_manifest.csv", index=False)

    report = [
        "# Incremental contribution of sequential and graph prediction",
        "",
        "All variants use the same frozen Seq+Graph checkpoint for each "
        "CADETS day/seed. Component ECDFs use comp_cal and thresholds use "
        "score_cal. All scores use a fixed Fisher denominator J=20; omitted "
        "slots are explicitly unavailable and contribute zero.",
        "",
        "## Per-day means",
        "",
        "| Day | Variant | Node AP | Entity AP | F1 |",
        "|---|---|---:|---:|---:|",
    ]
    for row in summary.itertuples(index=False):
        report.append(
            f"| {row.day} | {row.variant} | {row.node_ap:.4f} | "
            f"{row.entity_ap:.4f} | {row.f1:.4f} |"
        )
    report += [
        "",
        "## Paired deltas relative to SC",
        "",
        "| Variant | Delta Node AP [95% CI] | Delta Entity AP [95% CI] | "
        "Delta F1 [95% CI] |",
        "|---|---:|---:|---:|",
    ]
    for row in bootstrap.itertuples(index=False):
        report.append(
            f"| {row.variant} | {row.delta_node_ap_observed_mean:+.4f} "
            f"[{row.delta_node_ap_ci_low:+.4f}, "
            f"{row.delta_node_ap_ci_high:+.4f}] | "
            f"{row.delta_entity_ap_observed_mean:+.4f} "
            f"[{row.delta_entity_ap_ci_low:+.4f}, "
            f"{row.delta_entity_ap_ci_high:+.4f}] | "
            f"{row.delta_f1_observed_mean:+.4f} "
            f"[{row.delta_f1_ci_low:+.4f}, "
            f"{row.delta_f1_ci_high:+.4f}] |"
        )
    report += [
        "",
        "The confidence intervals use 1000 paired bootstrap draws over the "
        "nine day-seed pair deltas.",
    ]
    (output / "prediction_branch_increment.md").write_text(
        "\n".join(report) + "\n",
        encoding="utf-8",
    )

    metadata = {
        "baseline": "SC (9 semantic + 6 cumulative components)",
        "variants": {
            name: {
                "J": len(components),
                "listed_components": list(components),
                "active_components": sum(
                    not c.startswith("__disabled_slot_") for c in components
                ),
            }
            for name, components in VARIANTS.items()
        },
        "bootstrap_draws": args.bootstrap_draws,
    }
    (output / "run_metadata.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )

    print(f"[ok] wrote {output}")
    print(bootstrap.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
