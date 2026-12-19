"""Compare raw, one-sided, two-sided, and Fisher calibration on frozen scores."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import average_precision_score, roc_auc_score

try:
    from src.models.state import midrank_ecdf
except ImportError:  # pragma: no cover - standalone script compatibility
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from src.models.state import midrank_ecdf


META = {
    "partition", "window_idx", "host", "entity", "t_end", "n_events",
}
RULES = ("raw_standardized", "one_sided", "two_sided", "fisher")


def ecdf(samples: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Compute the mid-rank ECDF used by Eq. (7)."""
    return midrank_ecdf(samples, values)


def make_scores(raw: pd.DataFrame, components: list[str],
                benign: pd.DataFrame) -> pd.DataFrame:
    n = len(raw)
    values = {}
    for rule in RULES:
        values[rule] = np.full(n, np.nan)
    available_count = np.zeros(n, dtype=np.int32)
    for component in components:
        if component not in raw or component not in benign:
            continue
        x = raw[component].to_numpy(dtype=np.float64)
        b = benign[component].to_numpy(dtype=np.float64)
        b = b[np.isfinite(b)]
        if not len(b):
            continue
        med = float(np.median(b))
        q25, q75 = np.quantile(b, [0.25, 0.75])
        scale = max(float(q75 - q25), 1e-9)
        raw_z = np.abs((x - med) / scale)
        one = ecdf(b, x)
        two = 2.0 * np.minimum(one, 1.0 - one)
        fisher = -np.log(np.maximum(two, 1e-12))
        two_score = 1.0 - two
        finite = np.isfinite(x)
        for rule, score in (
            ("raw_standardized", raw_z),
            ("one_sided", one),
            ("two_sided", two_score),
            ("fisher", fisher),
        ):
            cur = values[rule]
            old = cur[finite]
            cur[finite] = np.where(
                np.isfinite(old), old + score[finite], score[finite]
            )
        available_count[finite] += 1
    denom = np.maximum(available_count, 1)
    for rule in ("raw_standardized", "one_sided", "two_sided"):
        values[rule] = np.nan_to_num(values[rule] / denom, nan=0.0)
    # The implemented Fisher rule is
    #   sum_j -log(2*min(z_j, 1-z_j)) / J,
    # where missing components contribute zero. Dividing by the number of
    # observed components would silently reintroduce the availability dilution
    # effect that the fixed-J rule is designed to remove.
    fisher_j = max(1, len(components))
    values["fisher"] = np.nan_to_num(values["fisher"] / fisher_j, nan=0.0)
    result = raw[[c for c in ("window_idx", "host", "entity", "t_end")
                  if c in raw]].copy()
    for rule in RULES:
        result[rule] = values[rule]
    result["available_count"] = available_count
    return result


def entity_top2(frame: pd.DataFrame, score_col: str) -> pd.DataFrame:
    group = frame.groupby(["host", "entity"], sort=False)
    score = group[score_col].apply(
        lambda values: float(np.mean(np.sort(values.to_numpy())[-2:]))
    )
    label = group["label"].max()
    return pd.DataFrame({"score": score, "label": label})


def _partition_reference(
    benign: pd.DataFrame,
    day: str,
    partition: str,
    config_dir: Path,
) -> pd.DataFrame:
    config_path = config_dir / f"cadets_{day}_full.yaml"
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    n = int(cfg["data"].get("limit_benign_windows", 0) or 0)
    if n <= 0:
        raise ValueError(f"{config_path} has no positive benign window limit")
    fracs = cfg["data"]["splits"]
    sizes = {
        name: int(round(float(fracs[name]) * n))
        for name in (
            "repr_train", "model_select", "comp_cal",
            "trend_train", "residual_ref", "score_cal",
        )
    }
    order = (
        "repr_train", "model_select", "comp_cal",
        "trend_train", "residual_ref", "score_cal",
    )
    if partition not in order:
        raise ValueError(f"unknown benign partition {partition!r}")
    start = sum(sizes[name] for name in order[:order.index(partition)])
    stop = start + sizes[partition]
    selected = benign[benign["window_idx"].between(start, stop - 1)]
    if selected.empty:
        raise ValueError(
            f"{config_path}: no {partition} rows in [{start}, {stop})"
        )
    return selected


def _benign_reference(
    benign: pd.DataFrame,
    day: str,
    mode: str,
    config_dir: Path,
) -> pd.DataFrame:
    if mode == "all_benign":
        return benign
    return _partition_reference(benign, day, "comp_cal", config_dir)


def ranking(y: np.ndarray, score: np.ndarray) -> tuple[float, float]:
    if not len(y) or y.sum() == 0 or y.sum() == len(y):
        return float("nan"), float("nan")
    return float(roc_auc_score(y, score)), float(average_precision_score(y, score))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", default="outputs/_review_queue/runs/p0_sixway")
    parser.add_argument("--raw-root", default="outputs/_review_queue/raw")
    parser.add_argument("--days", default="06,12,13")
    parser.add_argument("--seeds", default="17,29,41")
    parser.add_argument("--out", default="outputs/_review_queue/analysis/calibration")
    parser.add_argument(
        "--benign-reference",
        choices=("comp_cal", "all_benign"),
        default="comp_cal",
        help=(
            "comp_cal matches the formal run; all_benign is a separate "
            "calibration sensitivity audit"
        ),
    )
    parser.add_argument(
        "--config-dir", default="configs/_review_p0",
        help="six-way configs used to recover the comp_cal window range",
    )
    parser.add_argument(
        "--threshold-reference",
        choices=("score_cal", "comp_cal"),
        default="score_cal",
        help=(
            "partition used to choose each rule's benign 99.9th-percentile "
            "threshold; score_cal matches the formal run"
        ),
    )
    parser.add_argument(
        "--expected-components", type=int, default=20,
        help="fail unless the frozen Full state exposes exactly J components",
    )
    args = parser.parse_args()

    rows = []
    validation_rows = []
    for day in args.days.split(","):
        for seed in [int(x) for x in args.seeds.split(",")]:
            run = Path(args.run_root) / f"day{day}" / "full" / f"seed{seed}"
            prediction_path = run / "predictions.parquet"
            benign_path = Path(args.raw_root) / f"day{day}_seed{seed}_full_benign.parquet"
            test_path = Path(args.raw_root) / f"day{day}_seed{seed}_full_test.parquet"
            if not all(p.exists() for p in (prediction_path, benign_path, test_path)):
                print(f"[skip] day={day} seed={seed}: missing artifacts")
                continue
            predictions = pd.read_parquet(prediction_path)
            benign = pd.read_parquet(benign_path)
            test_raw = pd.read_parquet(test_path)
            components = [
                c for c in test_raw.columns
                if c not in META and c in benign.columns
            ]
            if len(components) != args.expected_components:
                raise ValueError(
                    f"{day}/seed{seed}: expected "
                    f"{args.expected_components} Full components, found "
                    f"{len(components)}: {components}"
                )
            key_cols = ["window_idx", "host", "entity"]
            for name, frame in (("benign", benign), ("test", test_raw)):
                if frame.duplicated(key_cols).any():
                    raise ValueError(f"{day}/seed{seed}: duplicate {name} keys")
            if test_raw[key_cols].duplicated().any():
                raise ValueError(f"{day}/seed{seed}: duplicate test keys")
            reference = _benign_reference(
                benign, day, args.benign_reference, Path(args.config_dir)
            )
            threshold_reference = _partition_reference(
                benign, day, args.threshold_reference, Path(args.config_dir)
            )
            threshold_scores = make_scores(
                threshold_reference, components, reference
            )
            test_scores = make_scores(test_raw, components, reference)
            keys = ["window_idx", "host", "entity"]
            if predictions.duplicated(keys).any():
                raise ValueError(
                    f"{day}/seed{seed}: duplicate prediction keys"
                )
            test_scores = test_scores.merge(
                predictions[keys + ["label"]], on=keys, how="left",
                validate="many_to_one",
            )
            if test_scores["label"].isna().any():
                raise ValueError(f"unmatched prediction labels for {run}")
            validation_rows.append({
                "day": day,
                "seed": seed,
                "components": len(components),
                "benign_reference": args.benign_reference,
                "benign_rows": len(reference),
                "threshold_reference": args.threshold_reference,
                "threshold_rows": len(threshold_reference),
                "test_rows": len(test_raw),
                "matched_rows": len(test_scores),
                "component_names": "|".join(components),
            })
            for rule in RULES:
                theta = float(threshold_scores[rule].quantile(0.999))
                y = test_scores["label"].to_numpy(dtype=float)
                score = test_scores[rule].to_numpy(dtype=float)
                auc, ap = ranking(y, score)
                pred = score > theta
                tp = int((pred & (y == 1)).sum())
                fp = int((pred & (y == 0)).sum())
                fn = int(((~pred) & (y == 1)).sum())
                entity = entity_top2(test_scores, rule)
                entity_auc, entity_ap = ranking(
                    entity["label"].to_numpy(dtype=float),
                    entity["score"].to_numpy(dtype=float),
                )
                rows.append({
                    "day": day, "seed": seed, "rule": rule,
                    "node_auc": auc, "node_ap": ap,
                    "entity_auc": entity_auc, "entity_ap": entity_ap,
                    "theta": theta,
                    "precision": tp / max(1, tp + fp),
                    "recall": tp / max(1, tp + fn),
                    "f1": 2 * tp / max(1, 2 * tp + fp + fn),
                })

    detail = pd.DataFrame(rows)
    output = Path(args.out)
    output.mkdir(parents=True, exist_ok=True)
    detail.to_csv(output / "calibration_variants_detail.csv", index=False)
    pd.DataFrame(validation_rows).to_csv(
        output / "calibration_variants_validation.csv", index=False
    )
    if len(detail):
        summary = detail.groupby(["day", "rule"], as_index=False).agg(
            node_auc_mean=("node_auc", "mean"),
            node_auc_sd=("node_auc", "std"),
            node_ap_mean=("node_ap", "mean"),
            node_ap_sd=("node_ap", "std"),
            entity_auc_mean=("entity_auc", "mean"),
            entity_auc_sd=("entity_auc", "std"),
            entity_ap_mean=("entity_ap", "mean"),
            entity_ap_sd=("entity_ap", "std"),
            f1_mean=("f1", "mean"),
            f1_sd=("f1", "std"),
        )
        summary.to_csv(output / "calibration_variants_summary.csv", index=False)
        print(summary.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
