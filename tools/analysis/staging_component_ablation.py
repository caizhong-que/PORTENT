"""Test replace/add variants for the degenerate cumulative staging component."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.analysis.behavior_state_attribution import (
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


SC = tuple(SEMANTIC_COMPONENTS) + tuple(CUMULATIVE_COMPONENTS)
P20 = ("graph", "time", "ctr_repeat", "rar_ctr", "rar_rel") + SC
DISABLED = tuple(f"__disabled_slot_{i:02d}" for i in range(1, 6))


def add_staging_features(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.sort_values(["entity", "window_idx"]).copy()
    group = out.groupby("entity", sort=False)
    out["staging_count_prior"] = out["cur_staging_writes"].cumsum() - out[
        "cur_staging_writes"
    ]
    out["staging_any_prior"] = (out["staging_count_prior"] > 0).astype(float)
    out["staging_max_prior"] = (
        group["cur_staging_writes"].cummax().groupby(out["entity"]).shift(1)
    ).fillna(0.0)
    out["staging_increment"] = np.maximum(
        0.0,
        out["cur_staging_writes"] - out["staging_max_prior"],
    )
    first_staging = (
        out.loc[out["cur_staging_writes"] > 0]
        .groupby("entity")["window_idx"]
        .min()
    )
    first_window = out["entity"].map(first_staging)
    out["staging_age_windows"] = np.where(
        first_window.notna() & (out["window_idx"] >= first_window),
        out["window_idx"] - first_window,
        np.nan,
    )
    return out


def make_scores(
    raw: pd.DataFrame,
    ref: pd.DataFrame,
    components: tuple[str, ...],
) -> np.ndarray:
    all_components = components + DISABLED
    total = np.zeros(len(raw), dtype=float)
    for component in all_components:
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
    return total / 20.0


def metrics(frame: pd.DataFrame, score: np.ndarray, theta: float) -> dict:
    y = frame.label.to_numpy(dtype=int)
    pred = score > theta
    tp = int((pred & (y == 1)).sum())
    fp = int((pred & (y == 0)).sum())
    fn = int(((~pred) & (y == 1)).sum())
    ent = entity_top2(frame.assign(score=score), "score")
    return {
        "node_auc": float(roc_auc_score(y, score)),
        "node_ap": float(average_precision_score(y, score)),
        "entity_auc": float(
            roc_auc_score(ent.label, ent.score)
        ),
        "entity_ap": float(
            average_precision_score(ent.label, ent.score)
        ),
        "precision": tp / max(1, tp + fp),
        "recall": tp / max(1, tp + fn),
        "f1": 2 * tp / max(1, 2 * tp + fp + fn),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--day", default="12")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument(
        "--raw-root",
        default="outputs/_behavior_state_attribution",
    )
    parser.add_argument(
        "--transition-features",
        default=None,
    )
    parser.add_argument(
        "--out",
        default="outputs/_midrank_rerun/staging_features",
    )
    args = parser.parse_args()

    out_dir = ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    root = ROOT / args.raw_root
    prefix = root / "raw" / f"day{args.day}_seed{args.seed}_superset"
    benign_raw = pd.read_parquet(Path(str(prefix) + "_benign.parquet"))
    test_raw = pd.read_parquet(Path(str(prefix) + "_test.parquet"))
    pred = pd.read_parquet(
        root / "frozen" / f"day{args.day}" / f"seed{args.seed}"
        / "frozen" / "predictions.parquet"
    )
    transition_path = args.transition_features or (
        f"outputs/_midrank_rerun/staging_features/"
        f"cadets_day{args.day}_transition_features.parquet"
    )
    transition = pd.read_parquet(ROOT / transition_path)
    transition["entity"] = transition.entity.astype(str).str.upper()
    keys = ["entity", "window_idx"]
    benign_raw["entity"] = benign_raw.entity.astype(str).str.upper()
    test_raw["entity"] = test_raw.entity.astype(str).str.upper()
    pred["entity"] = pred.entity.astype(str).str.upper()
    combined = pd.concat([benign_raw, test_raw], ignore_index=True)
    combined = combined.sort_values(["entity", "window_idx"]).copy()
    grouped = combined.groupby("entity", sort=False)
    combined["staging_count_prior"] = (
        combined["cum_staging_rate"].fillna(0.0)
        * combined["cum_n_events"].fillna(0.0)
    ).round()
    combined["staging_any_prior"] = (
        combined["staging_count_prior"] > 0
    ).astype(float)
    combined["staging_max_prior"] = (
        grouped["staging_writes"]
        .cummax()
        .groupby(combined["entity"], sort=False)
        .shift(1)
        .fillna(0.0)
    )
    combined["staging_increment"] = np.maximum(
        0.0,
        combined["staging_writes"] - combined["staging_max_prior"],
    )
    first_staging = (
        combined.loc[combined["staging_writes"] > 0]
        .groupby("entity")["window_idx"].min()
    )
    first_window = combined["entity"].map(first_staging)
    combined["staging_age_windows"] = np.where(
        first_window.notna() & (combined["window_idx"] >= first_window),
        combined["window_idx"] - first_window,
        np.nan,
    )
    extra_cols = [
        "staging_count_prior", "staging_any_prior",
        "staging_age_windows", "staging_max_prior", "staging_increment",
    ]
    benign_raw = benign_raw.merge(
        combined.loc[combined.partition.eq("benign"), keys + extra_cols],
        on=keys,
        how="left",
    )
    test_raw = test_raw.merge(
        combined.loc[combined.partition.eq("test"), keys + extra_cols],
        on=keys,
        how="left",
    )
    transition_cols = [
        c for c in transition.columns
        if c.startswith("cum_") and c not in {
            "cum_n_events", "cum_loader_hits", "cum_cred_hits",
            "cum_staging_writes", "cum_net_events", "cum_windows_seen",
            "cum_loader_rate", "cum_cred_rate", "cum_staging_rate",
            "cum_net_rate",
        }
    ]
    benign_raw = benign_raw.merge(
        transition[keys + transition_cols],
        on=keys,
        how="left",
    )
    test_raw = test_raw.merge(
        transition[keys + transition_cols],
        on=keys,
        how="left",
    )
    for column in transition_cols:
        benign_raw[column] = benign_raw[column].fillna(0.0)
        test_raw[column] = test_raw[column].fillna(0.0)
    raw = with_labels(test_raw, pred)

    comp_start, comp_stop = partition_range(
        args.day, "comp_cal", ROOT / "configs/_review_p0"
    )
    score_start, score_stop = partition_range(
        args.day, "score_cal", ROOT / "configs/_review_p0"
    )
    comp_cal = select_partition(benign_raw, comp_start, comp_stop)
    score_cal = select_partition(benign_raw, score_start, score_stop)

    variants = {
        "SC-rate": SC,
        "SC-count": tuple(
            c for c in SC if c != "cum_staging_rate"
        ) + ("staging_count_prior",),
        "SC-rate+count": SC + ("staging_count_prior",),
        "SC-rate+any": SC + ("staging_any_prior",),
        "SC-rate+age": SC + ("staging_age_windows",),
        "SC-rate+max": SC + ("staging_max_prior",),
        "SC-rate+increment": SC + ("staging_increment",),
        "SC-count+any": tuple(
            c for c in SC if c != "cum_staging_rate"
        ) + ("staging_count_prior", "staging_any_prior"),
        "SC-rate+count+any": SC + (
            "staging_count_prior",
            "staging_any_prior",
        ),
        "SC-count+any+age": tuple(
            c for c in SC if c != "cum_staging_rate"
        ) + (
            "staging_count_prior",
            "staging_any_prior",
            "staging_age_windows",
        ),
        "SC-rate+write-exec": SC + ("cum_write_exec_events",),
        "SC-rate+write-exec-other": SC + ("cum_write_exec_from_other",),
        "SC-rate+staging-write-exec": SC + (
            "cum_staging_write_exec_events",
        ),
        "SC-rate+producer-consumer": SC + (
            "cum_cross_producer_consumes",
        ),
        "SC-rate+products-executed": SC + (
            "cum_products_executed",
        ),
        "SC-count+write-exec+producer-consumer": tuple(
            c for c in SC if c != "cum_staging_rate"
        ) + (
            "staging_count_prior",
            "cum_write_exec_events",
            "cum_cross_producer_consumes",
        ),
        "Full-rate": P20,
        "Full-write-exec": tuple(
            c for c in P20 if c != "cum_staging_rate"
        ) + ("cum_write_exec_events",),
        "Full-count": tuple(
            c for c in P20 if c != "cum_staging_rate"
        ) + ("staging_count_prior",),
    }
    rows = []
    base = None
    base_node_ap = None
    base_entity_ap = None
    base_f1 = None
    for name, components in variants.items():
        test_score = make_scores(raw, comp_cal, components)
        score_ref = make_scores(score_cal, comp_cal, components)
        theta = float(np.quantile(score_ref, 0.999))
        if name == "SC-rate":
            base = test_score
        result = metrics(raw, test_score, theta)
        if name == "SC-rate":
            base_node_ap = result["node_ap"]
            base_entity_ap = result["entity_ap"]
            base_f1 = result["f1"]
            delta_node_ap = 0.0
            delta_entity_ap = 0.0
            delta_f1 = 0.0
        else:
            delta_node_ap = result["node_ap"] - base_node_ap
            delta_entity_ap = result["entity_ap"] - base_entity_ap
            delta_f1 = result["f1"] - base_f1
        rows.append({
            "variant": name,
            "n_components": len(components),
            "theta": theta,
            **result,
            "delta_node_ap": delta_node_ap,
            "delta_entity_ap": delta_entity_ap,
            "delta_f1": delta_f1,
        })
    result_df = pd.DataFrame(rows)
    result_df.to_csv(out_dir / "staging_component_results.csv", index=False)

    # Paired entity-cluster bootstrap for the entity-AP delta.
    base_entities = entity_top2(raw.assign(score=base), "score").reset_index()
    rng = np.random.default_rng(1700)
    bootstrap_rows = []
    for name, components in variants.items():
        if name == "SC-rate":
            continue
        score = make_scores(raw, comp_cal, components)
        ent = entity_top2(raw.assign(score=score), "score").reset_index()
        scores_delta = []
        for _ in range(1000):
            idx = rng.integers(0, len(base_entities), size=len(base_entities))
            agg = pd.DataFrame({
                "label": base_entities.label.to_numpy()[idx],
                "base": base_entities.score.to_numpy()[idx],
                "variant": ent.score.to_numpy()[idx],
            })
            scores_delta.append(
                average_precision_score(agg.label, agg.variant)
                - average_precision_score(agg.label, agg.base)
            )
        bootstrap_rows.append({
            "variant": name,
            "delta_entity_ap_mean": float(np.mean(scores_delta)),
            "ci_low": float(np.quantile(scores_delta, 0.025)),
            "ci_high": float(np.quantile(scores_delta, 0.975)),
        })
    pd.DataFrame(bootstrap_rows).to_csv(
        out_dir / "staging_component_bootstrap.csv",
        index=False,
    )

    lines = [
        f"# Staging-component ablation, CADETS {args.day}/seed {args.seed}",
        "",
        "All scores use mid-rank ECDF, fixed J=20, and score_cal thresholds.",
        "Cumulative count and max are lagged to strictly earlier windows.",
        "Staging age includes a first staging write in the current window.",
        "",
        "| Variant | Node AP | Entity AP | F1 | Delta Node AP | Delta Entity AP |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in result_df.itertuples(index=False):
        lines.append(
            f"| {row.variant} | {row.node_ap:.4f} | "
            f"{row.entity_ap:.4f} | {row.f1:.4f} | "
            f"{row.delta_node_ap:+.4f} | {row.delta_entity_ap:+.4f} |"
        )
    (out_dir / "staging_component_ablation.md").write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )
    print(result_df.round(4).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
