"""Report full-test versus common-key coverage for every matched baseline."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


DAYS = [
    ("2018-04-06", "06"),
    ("2018-04-12", "12"),
    ("2018-04-13", "13"),
]
BASE_METHODS = {
    "ThreaTrace": "outputs/_baselines/threatrace_full_test_loss.parquet",
    "FLASH": "outputs/_baselines/flash_sem_test_score.parquet",
    "ORTHRUS-1D-S": "outputs/_baselines/orthrus_1d_s_test_scores.parquet",
    "MAGIC": "outputs/_baselines/magic_full_test_scores.parquet",
}


def _entity(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    if "uuid" in frame.columns and "entity" not in frame.columns:
        frame = frame.rename(columns={"uuid": "entity"})
    frame["entity"] = (
        frame["entity"].astype(str).str.strip().str.upper()
    )
    return frame


def _map_windows(
    frame: pd.DataFrame,
    starts: np.ndarray,
    ends: np.ndarray,
    ids: np.ndarray,
) -> pd.DataFrame:
    windows = frame[
        ["window_start_ns", "window_end_ns"]
    ].drop_duplicates()
    mids = (
        windows.window_start_ns.to_numpy(dtype=np.int64)
        + windows.window_end_ns.to_numpy(dtype=np.int64)
    ) // 2
    pos = np.searchsorted(starts, mids, side="right") - 1
    valid = pos >= 0
    valid[valid] &= mids[valid] < ends[pos[valid]]
    mapped = windows.loc[valid].copy()
    mapped["window_idx"] = ids[pos[valid]]
    return frame.merge(
        mapped,
        on=["window_start_ns", "window_end_ns"],
        how="inner",
    )


def _stats(
    frame: pd.DataFrame,
    common: set[tuple[int, str]],
    scope: str,
) -> dict:
    key_frame = frame[["window_idx", "entity"]].drop_duplicates()
    keys = set(map(tuple, key_frame.to_numpy()))
    selected = key_frame[
        pd.MultiIndex.from_frame(key_frame).isin(
            pd.MultiIndex.from_tuples(list(common))
        )
    ]
    labels = frame[["window_idx", "entity", "label"]].drop_duplicates()
    full_pos = set(map(
        tuple,
        labels.loc[labels.label.eq(1), ["window_idx", "entity"]].to_numpy(),
    ))
    common_pos = full_pos & common
    entities = set(key_frame["entity"])
    positive_entities = set(
        labels.loc[labels.label.eq(1), "entity"]
    )
    selected_pos_entities = {
        entity for _window, entity in common_pos
    }
    return {
        "scope": scope,
        "full_node_windows": len(keys),
        "common_node_windows": len(common),
        "retained_rate": len(common) / max(1, len(keys)),
        "full_windows": int(key_frame.window_idx.nunique()),
        "common_windows": int(selected.window_idx.nunique())
        if len(selected) else 0,
        "full_entities": len(entities),
        "common_entities": int(selected.entity.nunique())
        if len(selected) else 0,
        "full_positive_node_windows": len(full_pos),
        "common_positive_node_windows": len(common_pos),
        "positive_nw_retained_rate": len(common_pos) / max(1, len(full_pos)),
        "full_positive_entities": len(positive_entities),
        "common_positive_entities": len(selected_pos_entities),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=".")
    parser.add_argument(
        "--manifest",
        default="outputs/_baselines/common_window_entity.parquet",
    )
    parser.add_argument(
        "--out",
        default="outputs/_baselines/common_key_coverage_by_method",
    )
    args = parser.parse_args()
    root = Path(args.root)
    manifest = pd.read_parquet(root / args.manifest)
    manifest["entity"] = manifest["entity"].astype(str).str.upper()
    stages = json.loads(
        (root / "data/processed/cadets_e3/attack_stages.json").read_text(
            encoding="utf-8"
        )
    )
    rows = []
    for date, day in DAYS:
        pseed = {}
        for seed in (17, 29, 41):
            path = (
                root
                / "outputs"
                / f"v4_{day}"
                / f"cadets_seed{seed}_flashrt_rep"
                / "predictions.parquet"
            )
            frame = pd.read_parquet(path)
            if "t_end" not in frame:
                ref_path = (
                    root
                    / "outputs"
                    / f"v4_{day}"
                    / "cadets_seed29_flashrt_rep"
                    / "predictions.parquet"
                )
                ref = pd.read_parquet(
                    ref_path,
                    columns=["window_idx", "host", "t_end"],
                ).drop_duplicates(["window_idx", "host"])
                if "t_end" not in ref.columns:
                    raise ValueError(f"missing t_end in {path} and {ref_path}")
                frame = frame.merge(
                    ref,
                    on=["window_idx", "host"],
                    how="left",
                    validate="many_to_one",
                )
            pseed[seed] = _entity(
                frame[["window_idx", "host", "entity", "t_end"]]
            )
        p_windows = (
            pseed[29][["window_idx", "host", "t_end"]]
            .drop_duplicates(["window_idx", "host"])
            .sort_values("t_end")
            .reset_index(drop=True)
        )
        ends = (p_windows.t_end * 1e9).astype("int64").to_numpy()
        starts = ends - int(15 * 1e9)
        p_windows["window_start_ns"] = starts
        p_windows["window_end_ns"] = ends

        stage = [s for s in stages if date in s["id"]]
        if not stage:
            raise ValueError(f"no stage for {date}")
        stage = stage[0]
        labels = {
            str(value).strip().upper()
            for value in json.loads(
                (root / f"data/processed/cadets_e3/cadets_labels_{day}.json")
                .read_text(encoding="utf-8")
            )
        }
        window_label = (
            p_windows.window_start_ns.le(int(stage["end_ns"]))
            & p_windows.window_end_ns.ge(int(stage["start_ns"]))
        )
        label_windows = set(
            p_windows.loc[window_label, "window_idx"].astype(int)
        )

        day_manifest = manifest[manifest["day"].eq(date)]
        common = set(
            map(
                tuple,
                day_manifest[["window_idx", "entity"]].to_numpy(),
            )
        )
        for seed, frame in pseed.items():
            frame = frame.copy()
            frame["label"] = (
                frame.entity.isin(labels)
                & frame.window_idx.isin(label_windows)
            ).astype(int)
            rows.append({
                "day": day,
                "method": "PORTENT",
                "seed": seed,
                **_stats(frame, common, "PORTENT"),
            })

        for method, rel in BASE_METHODS.items():
            frame = _entity(pd.read_parquet(root / rel))
            frame = _map_windows(frame, starts, ends,
                                 p_windows.window_idx.to_numpy())
            frame = (
                frame.groupby(["window_idx", "entity"], as_index=False)
                .agg(score=("score", "max"))
            )
            frame["label"] = (
                frame.entity.isin(labels)
                & frame.window_idx.isin(label_windows)
            ).astype(int)
            rows.append({
                "day": day,
                "method": method,
                "seed": 0,
                **_stats(frame, common, "matched_artifact"),
            })

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    detail = pd.DataFrame(rows)
    detail.to_csv(out.with_suffix(".csv"), index=False)
    lines = [
        "# Full-test versus common-key coverage",
        "",
        "Common keys are the intersection of every method and every PORTENT "
        "seed after PIDSMaker midpoint mapping.",
        "",
        "| Day | Method | Seed | Full NW | Common NW | Retained | "
        "Full +NW | Common +NW | Full +entities | Common +entities |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in detail.itertuples():
        day = str(row._asdict()["day"])
        seed = "" if row.seed == 0 else str(row.seed)
        lines.append(
            f"| {day} | {row.method} | {seed} | "
            f"{row.full_node_windows:,} | {row.common_node_windows:,} | "
            f"{row.retained_rate:.1%} | "
            f"{row.full_positive_node_windows:,} | "
            f"{row.common_positive_node_windows:,} | "
            f"{row.full_positive_entities:,} | "
            f"{row.common_positive_entities:,} |"
        )
    out.with_suffix(".md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    print(f"[ok] wrote {out.with_suffix('.csv')} and {out.with_suffix('.md')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
