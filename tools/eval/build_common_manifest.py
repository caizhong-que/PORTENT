"""Build a common (PORTENT window, entity) evaluation manifest.

PORTENT uses contiguous 15-second windows, while PIDSMaker creates data-driven
windows. Each PIDSMaker window is assigned to the PORTENT window containing its
midpoint; multiple PIDSMaker windows assigned to the same PORTENT window are
collapsed by maximum score. Scores are then compared only on the intersection
of (window_idx, UUID) keys available for every method and every PORTENT seed.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


DAYS = [
    ("2018-04-06", "v4_06", "06"),
    ("2018-04-12", "v4_12", "12"),
    ("2018-04-13", "v4_13", "13"),
]
BASE_METHODS = {
    "ThreaTrace": "outputs/_baselines/threatrace_full_test_loss.parquet",
    "FLASH": "outputs/_baselines/flash_sem_test_score.parquet",
    "ORTHRUS-1D-S": "outputs/_baselines/orthrus_1d_s_test_scores.parquet",
    "MAGIC": "outputs/_baselines/magic_full_test_scores.parquet",
}
VAL_METHODS = {
    "ThreaTrace": "outputs/_baselines/threatrace_full_val_loss.parquet",
    "FLASH": "outputs/_baselines/flash_sem_val_score.parquet",
    "ORTHRUS-1D-S": "outputs/_baselines/orthrus_1d_s_val_scores.parquet",
}


def add_entity(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    frame["entity"] = frame["entity"].astype(str).str.strip().str.upper()
    return frame


def map_to_portent_windows(
    frame: pd.DataFrame,
    p_starts: np.ndarray,
    p_ends: np.ndarray,
    p_ids: np.ndarray,
) -> pd.DataFrame:
    windows = frame[["window_start_ns", "window_end_ns"]].drop_duplicates()
    mids = (
        windows["window_start_ns"].to_numpy(dtype=np.int64)
        + windows["window_end_ns"].to_numpy(dtype=np.int64)
    ) // 2
    pos = np.searchsorted(p_starts, mids, side="right") - 1
    valid = pos >= 0
    valid[valid] &= mids[valid] < p_ends[pos[valid]]
    windows = windows.loc[valid].copy()
    windows["window_idx"] = p_ids[pos[valid]]
    return frame.merge(windows, on=["window_start_ns", "window_end_ns"], how="inner")


def get_thresholds(day: str, mapped: dict[str, pd.DataFrame],
                   stages: list[dict]) -> dict[str, float]:
    thresholds = {}
    for method, path in VAL_METHODS.items():
        val = pd.read_parquet(path)
        col = "score"
        thresholds[method] = float(val[col].quantile(0.999))

    stage = [s for s in stages if day in s["id"]]
    if stage:
        start, end = int(stage[0]["start_ns"]), int(stage[0]["end_ns"])
    else:
        start = end = -1
    magic = mapped["MAGIC"]
    benign = magic[~magic.window_start_ns.between(start, end)]
    thresholds["MAGIC"] = float(benign.score.quantile(0.999))
    return thresholds


def evaluate(y: np.ndarray, score: np.ndarray, pred: np.ndarray) -> dict:
    out = {
        "auroc": float(roc_auc_score(y, score)),
        "auprc": float(average_precision_score(y, score)),
    }
    tp = int((pred & (y == 1)).sum())
    fp = int((pred & (y == 0)).sum())
    fn = int(((~pred) & (y == 1)).sum())
    out.update({
        "tp": tp, "fp": fp, "fn": fn,
        "precision": tp / max(1, tp + fp),
        "recall": tp / max(1, tp + fn),
        "f1": 2 * tp / max(1, 2 * tp + fp + fn),
        "alerts": int(pred.sum()),
    })
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--n-window", type=float, default=15.0)
    ap.add_argument(
        "--manifest", default="outputs/_baselines/common_window_entity.parquet"
    )
    ap.add_argument(
        "--metrics", default="outputs/_baselines/matched_common_metrics.csv"
    )
    ap.add_argument(
        "--report", default="outputs/_baselines/matched_common_table.md"
    )
    ap.add_argument(
        "--table-csv", default="outputs/_baselines/matched_protocol_metrics.csv"
    )
    ap.add_argument(
        "--table-md", default="outputs/_baselines/matched_protocol_table.md"
    )
    args = ap.parse_args()
    root = Path(args.root)
    labels_dir = root / "data/processed/cadets_e3"
    stages = json.loads(
        (labels_dir / "attack_stages.json").read_text(encoding="utf-8")
    )
    rows = []
    manifests = []

    for day, folder, suffix in DAYS:
        pseed = {}
        for seed in (17, 29, 41):
            path = root / "outputs" / folder / f"cadets_seed{seed}_flashrt_rep" / "predictions.parquet"
            frame = pd.read_parquet(path)
            if "t_end" not in frame:
                ref_path = root / "outputs" / folder / "cadets_seed29_flashrt_rep" / "predictions.parquet"
                ref = pd.read_parquet(
                    ref_path, columns=["window_idx", "host", "t_end"]
                ).drop_duplicates(["window_idx", "host"])
                frame = frame.merge(
                    ref, on=["window_idx", "host"], how="left",
                    validate="many_to_one",
                )
            frame = add_entity(frame)
            pseed[seed] = frame

        p_windows = (
            pseed[29][["window_idx", "host", "t_end"]]
            .drop_duplicates(["window_idx", "host"])
            .sort_values("t_end")
            .reset_index(drop=True)
        )
        p_ends = (p_windows.t_end * 1e9).astype("int64").to_numpy()
        p_starts = p_ends - int(args.n_window * 1e9)
        p_windows["window_start_ns"] = p_starts
        p_windows["window_end_ns"] = p_ends

        mapped = {}
        for method, rel in BASE_METHODS.items():
            base = pd.read_parquet(root / rel)
            if "uuid" in base.columns:
                base = base.rename(columns={"uuid": "entity"})
            base = add_entity(base)
            base = map_to_portent_windows(
                base,
                p_starts,
                p_ends,
                p_windows.window_idx.to_numpy(dtype=np.int64),
            )
            base = (
                base.groupby(["window_idx", "entity"], as_index=False)
                .agg(score=("score", "max"),
                     window_start_ns=("window_start_ns", "min"),
                     window_end_ns=("window_end_ns", "max"))
            )
            mapped[method] = base

        thresholds = get_thresholds(day, mapped, stages)
        key_sets = [
            set(map(tuple, frame[["window_idx", "entity"]].to_numpy()))
            for frame in [*pseed.values(), *mapped.values()]
        ]
        common_keys = set.intersection(*key_sets)
        key_df = pd.DataFrame(sorted(common_keys), columns=["window_idx", "entity"])

        stage = [s for s in stages if day in s["id"]]
        if not stage:
            raise ValueError(f"no stage for {day}")
        stage = stage[0]
        labels = {
            str(v).strip().upper()
            for v in json.loads(
                (labels_dir / f"cadets_labels_{suffix}.json").read_text(
                    encoding="utf-8"
                )
            )
        }
        manifest = (
            key_df.merge(
                p_windows[["window_idx", "host", "window_start_ns", "window_end_ns"]],
                on="window_idx", how="left",
            )
            .assign(
                day=day,
                label=lambda x: (
                    x.entity.isin(labels)
                    & x.window_start_ns.le(int(stage["end_ns"]))
                    & x.window_end_ns.ge(int(stage["start_ns"]))
                ).astype(int),
            )
        )
        manifests.append(manifest)

        for seed, frame in pseed.items():
            cur = manifest.merge(
                frame[["window_idx", "entity", "final_score"]],
                on=["window_idx", "entity"], how="left", validate="one_to_one",
            )
            if cur.final_score.isna().any():
                raise ValueError(f"missing PORTENT seed {seed} keys")
            pred = cur.final_score.to_numpy() > float(
                json.loads(
                    (root / "outputs" / folder
                     / f"cadets_seed{seed}_flashrt_rep" / "metrics.json").read_text(
                        encoding="utf-8"
                    )
                )["threshold"]
            )
            node = evaluate(cur.label.to_numpy(), cur.final_score.to_numpy(), pred)
            ent = (
                cur.groupby("entity")
                .agg(
                    score=("final_score",
                           lambda x: float(np.sort(x.to_numpy())[-min(2, len(x)):].mean())),
                    label=("label", "max"),
                )
            )
            erank = {
                "auc": float(roc_auc_score(ent.label, ent.score)),
                "ap": float(average_precision_score(ent.label, ent.score)),
            }
            rows.append({
                "method": "PORTENT", "seed": seed, "day": day,
                **node, **{"entity_top2_auc": erank["auc"],
                          "entity_top2_ap": erank["ap"]},
                "stage_detected": int(
                    (pred & (cur.label.to_numpy() == 1)).any()
                ),
            })

        for method, frame in mapped.items():
            cur = manifest.merge(
                frame[["window_idx", "entity", "score"]],
                on=["window_idx", "entity"], how="left", validate="one_to_one",
            )
            if cur.score.isna().any():
                raise ValueError(f"missing {method} keys")
            pred = cur.score.to_numpy() > thresholds[method]
            node = evaluate(cur.label.to_numpy(), cur.score.to_numpy(), pred)
            ent = (
                cur.groupby("entity")
                .agg(
                    score=("score",
                           lambda x: float(np.sort(x.to_numpy())[-min(2, len(x)):].mean())),
                    label=("label", "max"),
                )
            )
            rows.append({
                "method": method, "seed": 0, "day": day,
                **node, **{
                    "entity_top2_auc": float(roc_auc_score(ent.label, ent.score)),
                    "entity_top2_ap": float(average_precision_score(ent.label, ent.score)),
                },
                "stage_detected": int(
                    (pred & (cur.label.to_numpy() == 1)).any()
                ),
            })

    out = pd.DataFrame(rows)
    out.to_csv(args.metrics, index=False)
    pd.concat(manifests, ignore_index=True).to_parquet(
        args.manifest, index=False
    )

    summary_rows = []
    lines = [
        "# Common (window, UUID) matched comparison",
        "",
        "All rows use the intersection of keys available for all methods and "
        "all PORTENT seeds. PIDSMaker windows are assigned by midpoint to the "
        "containing 15-s PORTENT window.",
        "",
        "| Method | Day | Node AUC | Node AP | Entity top2 AUC | Entity top2 AP | P / R / F1 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for (method, day), group in out.groupby(["method", "day"], sort=False):
        row = {"method": method, "test_day": day}
        for metric, out_name in (
            ("auroc", "node_auc"),
            ("auprc", "node_ap"),
            ("entity_top2_auc", "entity_top2_auc"),
            ("entity_top2_ap", "entity_top2_ap"),
            ("precision", "operating_precision"),
            ("recall", "operating_recall"),
            ("f1", "operating_f1"),
        ):
            row[out_name] = float(group[metric].mean())
            row[f"{out_name}_sd"] = (
                float(group[metric].std(ddof=1))
                if method == "PORTENT" else np.nan
            )
        row["stage_detected"] = int(group.stage_detected.sum())
        row["stage_total"] = len(group)
        summary_rows.append(row)
        lines.append(
            f"| {method} | {day} | {group.auroc.mean():.4f} | "
            f"{group.auprc.mean():.4f} | {group.entity_top2_auc.mean():.4f} | "
            f"{group.entity_top2_ap.mean():.4f} | "
            f"{group.precision.mean():.3f} / {group.recall.mean():.3f} / "
            f"{group.f1.mean():.3f} |"
        )
    Path(args.report).write_text("\n".join(lines) + "\n", encoding="utf-8")
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(args.table_csv, index=False)
    table_lines = [
        "# Matched-protocol CADETS E3 comparison",
        "",
        "All methods are evaluated on the common intersection of "
        "(15-second window, entity UUID) keys available for every method and "
        "every PORTENT seed.",
        "",
        "| Method | Day | Node AUC | Node AP | Entity top2 AUC | "
        "Entity top2 AP | P / R / F1 | Stage |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for _, row in summary.iterrows():
        if row.method == "PORTENT":
            cell = lambda key: f"{row[key]:.4f} ± {row[key + '_sd']:.4f}"
            prf = (
                f"{row.operating_precision:.3f} ± "
                f"{row.operating_precision_sd:.3f} / "
                f"{row.operating_recall:.3f} ± {row.operating_recall_sd:.3f} / "
                f"{row.operating_f1:.3f} ± {row.operating_f1_sd:.3f}"
            )
        else:
            cell = lambda key: f"{row[key]:.4f}"
            prf = (
                f"{row.operating_precision:.3f} / "
                f"{row.operating_recall:.3f} / {row.operating_f1:.3f}"
            )
        table_lines.append(
            f"| {row.method} | {row.test_day[5:]} | {cell('node_auc')} | "
            f"{cell('node_ap')} | {cell('entity_top2_auc')} | "
            f"{cell('entity_top2_ap')} | {prf} | "
            f"{int(row.stage_detected)}/{int(row.stage_total)} |"
        )
    table_lines.extend([
        "",
        "PORTENT values are mean ± SD over seeds 17, 29 and 41. Full per-seed "
        "entity-stream cluster-bootstrap intervals are in `portent_seed_ci.md`.",
    ])
    Path(args.table_md).write_text(
        "\n".join(table_lines) + "\n", encoding="utf-8"
    )
    print(f"[ok] manifest={len(pd.concat(manifests))} rows")
    print(
        f"[ok] wrote {args.metrics}, {args.report}, {args.manifest}, "
        f"{args.table_csv}, {args.table_md}"
    )


if __name__ == "__main__":
    main()
