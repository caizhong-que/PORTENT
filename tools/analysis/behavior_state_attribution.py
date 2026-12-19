"""Same-checkpoint attribution and dimension-matched controls for PORTENT."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import average_precision_score, roc_auc_score


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.eval.calibration_variants import make_scores, entity_top2
from src.models.semantic_state import (
    COMPONENT_NAMES as SEMANTIC_COMPONENTS,
    CUMULATIVE_COMPONENT_NAMES as SEMANTIC_CUMULATIVE,
)


DAYS = ("06", "12", "13")
SEEDS = (17, 29, 41)
N4 = ("rel", "ctr", "time", "graph")
P5 = ("graph", "time", "ctr_repeat", "rar_ctr", "rar_rel")
N13 = N4 + tuple(SEMANTIC_COMPONENTS)
N19 = N13 + tuple(SEMANTIC_CUMULATIVE)
P14 = P5 + tuple(SEMANTIC_COMPONENTS)
P20 = P14 + tuple(SEMANTIC_CUMULATIVE)
VARIANTS = {
    "N4_seq_graph": N4,
    "N13_strict_context": N13,
    "N19_strict_full": N19,
    "P5_graph_support": P5,
    "P14_production_context": P14,
    "P20_production_full": P20,
}


def ranking(y: np.ndarray, score: np.ndarray) -> tuple[float, float]:
    if not len(y) or not y.sum() or y.sum() == len(y):
        return float("nan"), float("nan")
    return (
        float(roc_auc_score(y, score)),
        float(average_precision_score(y, score)),
    )


def partition_range(day: str, partition: str, config_dir: Path) -> tuple[int, int]:
    cfg = yaml.safe_load(
        (config_dir / f"cadets_{day}_full.yaml").read_text(encoding="utf-8")
    )
    n = int(cfg["data"]["limit_benign_windows"])
    order = (
        "repr_train", "model_select", "comp_cal",
        "trend_train", "residual_ref", "score_cal",
    )
    sizes = {
        name: int(round(float(cfg["data"]["splits"][name]) * n))
        for name in order
    }
    start = sum(sizes[name] for name in order[:order.index(partition)])
    return start, start + sizes[partition]


def select_partition(frame: pd.DataFrame, start: int, stop: int) -> pd.DataFrame:
    out = frame[frame.window_idx.between(start, stop - 1)].copy()
    if out.empty:
        raise ValueError(f"empty partition [{start}, {stop})")
    return out


def with_labels(
    raw: pd.DataFrame,
    predictions: pd.DataFrame,
) -> pd.DataFrame:
    keys = ["window_idx", "host", "entity"]
    labels = predictions[keys + ["label"]].drop_duplicates(keys)
    out = raw.merge(labels, on=keys, how="left", validate="one_to_one")
    if out.label.isna().any():
        raise ValueError("unmatched labels in frozen raw matrix")
    return out


def score_variant(
    raw: pd.DataFrame,
    ref: pd.DataFrame,
    threshold_ref: pd.DataFrame,
    components: tuple[str, ...] | list[str],
) -> dict:
    comps = list(components)
    test_scores = make_scores(raw, comps, ref)
    test_scores = test_scores.merge(
        raw[["window_idx", "host", "entity", "label"]],
        on=["window_idx", "host", "entity"],
        how="left",
        validate="one_to_one",
    )
    th_scores = make_scores(threshold_ref, comps, ref)
    theta = float(th_scores.fisher.quantile(0.999))
    y = test_scores.label.to_numpy(dtype=float)
    score = test_scores.fisher.to_numpy(dtype=float)
    pred = score > theta
    tp = int((pred & (y == 1)).sum())
    fp = int((pred & (y == 0)).sum())
    fn = int(((~pred) & (y == 1)).sum())
    ent = entity_top2(test_scores, "fisher")
    entity_auc, entity_ap = ranking(
        ent.label.to_numpy(dtype=float),
        ent.score.to_numpy(dtype=float),
    )
    node_auc, node_ap = ranking(y, score)
    return {
        "node_auc": node_auc,
        "node_ap": node_ap,
        "entity_auc": entity_auc,
        "entity_ap": entity_ap,
        "precision": tp / max(1, tp + fp),
        "recall": tp / max(1, tp + fn),
        "f1": 2 * tp / max(1, 2 * tp + fp + fn),
        "theta": theta,
        "n": len(y),
        "n_positive": int(y.sum()),
    }


def bootstrap_mean_ci(
    values: np.ndarray,
    draws: int = 5000,
    seed: int = 17,
) -> tuple[float, float]:
    values = np.asarray(values, dtype=float)
    if not len(values):
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = np.empty(draws, dtype=float)
    for i in range(draws):
        means[i] = rng.choice(values, size=len(values), replace=True).mean()
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def add_constant_mask_controls(
    frame: pd.DataFrame,
    donors: list[str],
    kind: str,
    rng: np.random.Generator,
    gaussian_stats: dict[str, tuple[float, float]],
) -> tuple[pd.DataFrame, list[str]]:
    out = frame.copy()
    names = []
    for j in range(16):
        donor = out[donors[j % len(donors)]].to_numpy(dtype=np.float64)
        finite = np.isfinite(donor)
        if kind == "shuffle":
            values = donor.copy()
            rng.shuffle(values)
        else:
            mean, std = gaussian_stats[donors[j % len(donors)]]
            values = rng.normal(mean, std, size=len(out))
            if kind == "masked_gaussian":
                values[~finite] = np.nan
        name = f"random_{kind}_{j:02d}"
        out[name] = values
        names.append(name)
    return out, names


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--root", default="outputs/_behavior_state_attribution"
    )
    ap.add_argument("--config-dir", default="configs/_review_p0")
    ap.add_argument("--random-draws", type=int, default=50)
    ap.add_argument("--out", default="outputs/_behavior_state_attribution/analysis")
    args = ap.parse_args()
    root = ROOT / args.root
    output = ROOT / args.out
    output.mkdir(parents=True, exist_ok=True)
    config_dir = ROOT / args.config_dir

    detail_rows = []
    delta_rows = []
    loo_rows = []
    group_rows = []
    random_rows = []
    budget_rows = []

    for day in DAYS:
        comp_start, comp_stop = partition_range(day, "comp_cal", config_dir)
        sc_start, sc_stop = partition_range(day, "score_cal", config_dir)
        for seed in SEEDS:
            prefix = root / "raw" / f"day{day}_seed{seed}_superset"
            benign = pd.read_parquet(Path(str(prefix) + "_benign.parquet"))
            test = pd.read_parquet(Path(str(prefix) + "_test.parquet"))
            frozen = root / "frozen" / f"day{day}" / f"seed{seed}" / "frozen"
            pred = pd.read_parquet(frozen / "predictions.parquet")
            missing = [
                c for c in COMPONENT_UNION
                if c not in benign.columns or c not in test.columns
            ]
            if missing:
                raise ValueError(
                    f"day{day}/seed{seed}: missing superset columns {missing}"
                )
            ref = select_partition(benign, comp_start, comp_stop)
            threshold_ref = select_partition(benign, sc_start, sc_stop)
            raw = with_labels(test, pred)

            variant_metrics = {}
            for name, comps in VARIANTS.items():
                metrics = score_variant(raw, ref, threshold_ref, comps)
                variant_metrics[name] = metrics
                detail_rows.append({
                    "day": day, "seed": seed, "variant": name,
                    "n_components": len(comps),
                    "state_dim": 2 * len(comps),
                    **metrics,
                })
            base = variant_metrics["N4_seq_graph"]
            for name, metrics in variant_metrics.items():
                if name == "N4_seq_graph":
                    continue
                delta_rows.append({
                    "day": day, "seed": seed, "variant": name,
                    "delta_node_ap": metrics["node_ap"] - base["node_ap"],
                    "delta_entity_ap": (
                        metrics["entity_ap"] - base["entity_ap"]
                    ),
                    "delta_f1": metrics["f1"] - base["f1"],
                })

            # Leave one production component out while retaining fixed J=20.
            for dropped in P20:
                r = ref.copy()
                t = threshold_ref.copy()
                x = raw.copy()
                for frame in (r, t, x):
                    frame[dropped] = np.nan
                metrics = score_variant(x, r, t, P20)
                loo_rows.append({
                    "day": day, "seed": seed, "dropped": dropped,
                    "delta_node_ap": (
                        metrics["node_ap"]
                        - variant_metrics["P20_production_full"]["node_ap"]
                    ),
                    "delta_entity_ap": (
                        metrics["entity_ap"]
                        - variant_metrics["P20_production_full"]["entity_ap"]
                    ),
                    "delta_f1": (
                        metrics["f1"]
                        - variant_metrics["P20_production_full"]["f1"]
                    ),
                })

            for group_name, group in (
                ("semantic", SEMANTIC_COMPONENTS),
                ("cumulative", SEMANTIC_CUMULATIVE),
                ("interaction", P5),
            ):
                r, t, x = ref.copy(), threshold_ref.copy(), raw.copy()
                for comp in group:
                    for frame in (r, t, x):
                        frame[comp] = np.nan
                metrics = score_variant(x, r, t, P20)
                group_rows.append({
                    "day": day, "seed": seed, "dropped_group": group_name,
                    "n_dropped": len(group),
                    "delta_node_ap": (
                        metrics["node_ap"]
                        - variant_metrics["P20_production_full"]["node_ap"]
                    ),
                    "delta_entity_ap": (
                        metrics["entity_ap"]
                        - variant_metrics["P20_production_full"]["entity_ap"]
                    ),
                    "delta_f1": (
                        metrics["f1"]
                        - variant_metrics["P20_production_full"]["f1"]
                    ),
                })

            # Dimension-matched controls: 4 real + 16 controls = J20, 40-D.
            donor_pool = [
                c for c in P20 if c in set(P20) - set(N4)
            ]
            if len(donor_pool) < 16:
                donor_pool = list(dict.fromkeys([*donor_pool, *P20]))
            donor_pool = donor_pool[:16]
            gaussian_stats = {}
            for donor in donor_pool:
                vals = ref[donor].to_numpy(dtype=np.float64)
                vals = vals[np.isfinite(vals)]
                gaussian_stats[donor] = (
                    float(np.mean(vals)) if len(vals) else 0.0,
                    max(float(np.std(vals)) if len(vals) else 1.0, 1e-6),
                )
            real_delta_node = (
                variant_metrics["P20_production_full"]["node_ap"]
                - base["node_ap"]
            )
            real_delta_entity = (
                variant_metrics["P20_production_full"]["entity_ap"]
                - base["entity_ap"]
            )
            for kind in ("gaussian", "masked_gaussian", "shuffle"):
                values = []
                for draw in range(args.random_draws):
                    seed_value = (
                        int(seed) * 100000
                        + int(day) * 1000
                        + draw * 10
                        + {"gaussian": 1, "masked_gaussian": 2, "shuffle": 3}[kind]
                    )
                    rng = np.random.default_rng(seed_value)
                    r = ref.copy()
                    t = threshold_ref.copy()
                    x = raw.copy()
                    r, names = add_constant_mask_controls(
                        r, donor_pool, kind, rng, gaussian_stats
                    )
                    t, _ = add_constant_mask_controls(
                        t, donor_pool, kind, rng, gaussian_stats
                    )
                    x, _ = add_constant_mask_controls(
                        x, donor_pool, kind, rng, gaussian_stats
                    )
                    metrics = score_variant(
                        x, r, t, list(N4) + names
                    )
                    values.append((
                        metrics["node_ap"] - base["node_ap"],
                        metrics["entity_ap"] - base["entity_ap"],
                    ))
                arr = np.asarray(values)
                random_rows.append({
                    "day": day, "seed": seed, "control": kind,
                    "draws": args.random_draws,
                    "real_delta_node_ap": real_delta_node,
                    "real_delta_entity_ap": real_delta_entity,
                    "random_node_ap_p95": float(np.quantile(arr[:, 0], 0.95)),
                    "random_entity_ap_p95": float(
                        np.quantile(arr[:, 1], 0.95)
                    ),
                    "node_ap_percentile": float(
                        (arr[:, 0] <= real_delta_node).mean()
                    ),
                    "entity_ap_percentile": float(
                        (arr[:, 1] <= real_delta_entity).mean()
                    ),
                })

            for branch in ("seq_graph", "seq_graph_context", "full"):
                cfg_path = config_dir / f"cadets_{day}_{branch}.yaml"
                cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
                ckpt = (
                    ROOT / "outputs/_review_queue/runs/p0_sixway"
                    / f"day{day}" / branch / f"seed{seed}"
                    / "checkpoints/repr_best.pt"
                )
                if ckpt.exists():
                    import torch
                    payload = torch.load(
                        ckpt, map_location="cpu", weights_only=False
                    )
                    budget_rows.append({
                        "day": day, "seed": seed, "branch": branch,
                        "epochs": cfg["train"]["epochs"],
                        "patience": cfg["train"]["early_stop_patience"],
                        "probe": cfg["train"].get("epoch_test_probe", 0),
                        "best_epoch": payload.get("best_epoch"),
                        "last_epoch": payload.get("epoch"),
                    })

    detail = pd.DataFrame(detail_rows)
    detail.to_csv(output / "state_family_detail.csv", index=False)
    deltas = pd.DataFrame(delta_rows)
    deltas.to_csv(output / "state_family_deltas.csv", index=False)
    delta_summary_rows = []
    for variant, group in deltas.groupby("variant"):
        row = {"variant": variant, "n_pairs": len(group)}
        for metric in ("node_ap", "entity_ap", "f1"):
            col = f"delta_{metric}"
            lo, hi = bootstrap_mean_ci(
                group[col].to_numpy(), seed=17 + len(delta_summary_rows)
            )
            row[f"{col}_mean"] = float(group[col].mean())
            row[f"{col}_sd"] = float(group[col].std(ddof=1))
            row[f"{col}_ci_low"] = lo
            row[f"{col}_ci_high"] = hi
        delta_summary_rows.append(row)
    delta_summary = pd.DataFrame(delta_summary_rows)
    delta_summary.to_csv(output / "state_family_delta_summary.csv", index=False)
    loo = pd.DataFrame(loo_rows)
    loo.to_csv(output / "leave_one_component_out.csv", index=False)
    groups = pd.DataFrame(group_rows)
    groups.to_csv(output / "group_deletions.csv", index=False)
    random_df = pd.DataFrame(random_rows)
    random_df.to_csv(output / "dimension_matched_controls.csv", index=False)
    budgets = pd.DataFrame(budget_rows)
    budgets.to_csv(output / "training_budget_audit.csv", index=False)

    summary = detail.groupby(["day", "variant"], as_index=False).agg(
        node_ap=("node_ap", "mean"),
        node_ap_sd=("node_ap", "std"),
        entity_ap=("entity_ap", "mean"),
        entity_ap_sd=("entity_ap", "std"),
        f1=("f1", "mean"),
    )
    summary.to_csv(output / "state_family_summary.csv", index=False)
    lines = [
        "# Same-checkpoint behavioral-state attribution",
        "",
        "All rows use the same frozen Seq+Graph checkpoint for each day/seed. "
        "Component ECDFs use comp_cal and thresholds use score_cal.",
        "",
        "| Day | Variant | J | Node AP | Entity AP | F1 |",
        "|---|---|---:|---:|---:|---:|",
    ]
    dims = detail[["variant", "n_components"]].drop_duplicates().set_index(
        "variant"
    ).n_components
    for row in summary.itertuples():
        lines.append(
            f"| {row.day} | {row.variant} | {dims[row.variant]} | "
            f"{row.node_ap:.4f} ± {row.node_ap_sd:.4f} | "
            f"{row.entity_ap:.4f} ± {row.entity_ap_sd:.4f} | "
            f"{row.f1:.3f} |"
        )
    lines.extend([
        "",
        "## Paired state-family deltas relative to N4",
        "",
        "| Variant | ΔNode AP [95% CI] | ΔEntity AP [95% CI] | ΔF1 [95% CI] |",
        "|---|---:|---:|---:|",
    ])
    for row in delta_summary.itertuples():
        lines.append(
            f"| {row.variant} | "
            f"{row.delta_node_ap_mean:+.4f} "
            f"[{row.delta_node_ap_ci_low:+.4f}, "
            f"{row.delta_node_ap_ci_high:+.4f}] | "
            f"{row.delta_entity_ap_mean:+.4f} "
            f"[{row.delta_entity_ap_ci_low:+.4f}, "
            f"{row.delta_entity_ap_ci_high:+.4f}] | "
            f"{row.delta_f1_mean:+.4f} "
            f"[{row.delta_f1_ci_low:+.4f}, "
            f"{row.delta_f1_ci_high:+.4f}] |"
        )
    lines.extend([
        "",
        "## Dimension-matched controls",
        "",
        "| Day | Seed | Control | Real ΔNode AP | Random p95 | "
        "Node pct | Real ΔEntity AP | Random p95 | Entity pct |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|",
    ])
    for row in random_df.itertuples():
        lines.append(
            f"| {row.day} | {row.seed} | {row.control} | "
            f"{row.real_delta_node_ap:+.4f} | {row.random_node_ap_p95:+.4f} | "
            f"{row.node_ap_percentile:.1%} | "
            f"{row.real_delta_entity_ap:+.4f} | "
            f"{row.random_entity_ap_p95:+.4f} | "
            f"{row.entity_ap_percentile:.1%} |"
        )
    if len(groups):
        group_summary = groups.groupby("dropped_group", as_index=False).agg(
            delta_node_ap=("delta_node_ap", "mean"),
            delta_entity_ap=("delta_entity_ap", "mean"),
            delta_f1=("delta_f1", "mean"),
            n_pairs=("day", "size"),
        )
        lines.extend([
            "",
            "## Group deletion from P20",
            "",
            "| Dropped group | Pairs | ΔNode AP | ΔEntity AP | ΔF1 |",
            "|---|---:|---:|---:|---:|",
        ])
        for row in group_summary.itertuples():
            lines.append(
                f"| {row.dropped_group} | {row.n_pairs} | "
                f"{row.delta_node_ap:+.4f} | {row.delta_entity_ap:+.4f} | "
                f"{row.delta_f1:+.4f} |"
            )
    if len(loo):
        loo_summary = loo.groupby("dropped", as_index=False).agg(
            delta_node_ap=("delta_node_ap", "mean"),
            delta_entity_ap=("delta_entity_ap", "mean"),
            delta_f1=("delta_f1", "mean"),
            n_pairs=("day", "size"),
        ).sort_values("delta_entity_ap")
        lines.extend([
            "",
            "## Largest mean effects of deleting one P20 component",
            "",
            "| Dropped component | ΔNode AP | ΔEntity AP | ΔF1 |",
            "|---|---:|---:|---:|",
        ])
        for row in loo_summary.head(10).itertuples():
            lines.append(
                f"| {row.dropped} | {row.delta_node_ap:+.4f} | "
                f"{row.delta_entity_ap:+.4f} | {row.delta_f1:+.4f} |"
            )
    if len(budgets):
        lines.extend([
            "",
            "## Training-budget audit",
            "",
            "| Branch | Seeds | Epochs | Patience | Probe | Best epoch |",
            "|---|---:|---:|---:|---:|---|",
        ])
        for branch, group in budgets.groupby("branch"):
            best = sorted(group.best_epoch.dropna().astype(int).tolist())
            lines.append(
                f"| {branch} | {len(group)} | "
                f"{int(group.epochs.iloc[0])} | {int(group.patience.iloc[0])} | "
                f"{int(group.probe.iloc[0])} | {best} |"
            )
    (output / "behavior_state_attribution.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    print(f"[ok] wrote {output / 'behavior_state_attribution.md'}")
    return 0


COMPONENT_UNION = list(dict.fromkeys([*N4, *P20]))


if __name__ == "__main__":
    raise SystemExit(main())
