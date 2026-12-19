"""Batch-level pre-attack evaluation for CLEARSCOPE file-birth cohorts."""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


def evaluate(cohorts: pd.DataFrame, times: dict[int, float],
             stage: dict, policy: str, score_col: str,
             time_col: str) -> pd.DataFrame:
    rows = []
    ordered = cohorts.sort_values(score_col, ascending=False)
    for k in (1, 5, 10, 20, 50, 100):
        top = ordered.head(k).copy()
        top["alert_time"] = top[time_col].map(
            lambda w: times.get(int(w)) if pd.notna(w) else None
        )
        attack = top[top.positive_entities_global > 0]
        before = attack[
            attack.alert_time.notna()
            & (attack.alert_time < stage["start_ns"] / 1e9)
        ]
        during = attack[
            attack.alert_time.notna()
            & (attack.alert_time >= stage["start_ns"] / 1e9)
            & (attack.alert_time <= stage["end_ns"] / 1e9)
        ]
        lead = None
        if len(before):
            lead = stage["start_ns"] / 1e9 - float(
                before.alert_time.min()
            )
        rows.append({
            "policy": policy,
            "k": k,
            "attack_cohorts": int(
                (top.positive_entities_global > 0).sum()
            ),
            "attack_files_global": int(
                top.positive_entities_global.sum()
            ),
            "candidate_files": int(top.files.sum()),
            "file_precision": (
                float(top.positive_entities_global.sum() / top.files.sum())
                if top.files.sum() else 0.0
            ),
            "pre_stage_attack_cohorts": int(len(before)),
            "in_stage_attack_cohorts": int(len(during)),
            "max_lead_seconds": lead,
        })
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--cohorts",
        default="outputs/_audit/clearscope_file_semantics_cohorts.csv",
    )
    ap.add_argument(
        "--predictions",
        default="outputs/clearscope_online_stream/"
                "clearscope_seed17_flashrt_rep/predictions.parquet",
    )
    ap.add_argument(
        "--stages",
        default="data/processed/clearscope_e3/clearscope_attack_stages.json",
    )
    ap.add_argument(
        "--out",
        default="outputs/_audit/clearscope_batch_protocol",
    )
    args = ap.parse_args()
    cohorts = pd.read_csv(args.cohorts)
    pred = pd.read_parquet(
        args.predictions, columns=["window_idx", "t_end"]
    )
    times = (
        pred.drop_duplicates("window_idx")
        .set_index("window_idx").t_end.to_dict()
    )
    stage = json.loads(Path(args.stages).read_text(encoding="utf-8"))[0]

    immediate = evaluate(
        cohorts, times, stage, "birth_immediate",
        score_col="score", time_col="window_idx",
    )
    confirmed = evaluate(
        cohorts, times, stage, "producer_confirmed",
        score_col="birth_confirmed_score", time_col="confirmation_window",
    )
    detail = pd.concat([immediate, confirmed], ignore_index=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    detail.to_csv(out.with_suffix(".csv"), index=False)
    lines = [
        "# CLEARSCOPE batch-level pre-attack protocol",
        "",
        "A cohort is one `(birth window, first readers, first writers)` "
        "group of new file objects. The confirmation policy emits one alert "
        "when a cohort file is later written by a producer absent from the "
        "benign reference.",
        "",
        "| Policy | Top-k cohorts | Attack cohorts | Attack files | "
        "Candidate files | File precision | Pre-stage attack cohorts | "
        "In-stage attack cohorts | Max lead |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for _, r in detail.iterrows():
        lead = (
            "NA" if pd.isna(r.max_lead_seconds)
            else f"{r.max_lead_seconds / 60:.1f} min"
        )
        lines.append(
            f"| {r.policy} | {int(r.k)} | {int(r.attack_cohorts)} | "
            f"{int(r.attack_files_global)} | {int(r.candidate_files)} | "
            f"{r.file_precision:.2%} | "
            f"{int(r.pre_stage_attack_cohorts)} | "
            f"{int(r.in_stage_attack_cohorts)} | {lead} |"
        )
    stage_start = datetime.fromtimestamp(
        stage["start_ns"] / 1e9, timezone.utc
    )
    stage_end = datetime.fromtimestamp(
        stage["end_ns"] / 1e9, timezone.utc
    )
    lines += [
        "",
        f"Official stage: `{stage_start.isoformat()} – {stage_end.isoformat()}`.",
        "",
        "The global attack-file counts use entity-level ground truth and are "
        "reported for candidate coverage. Pre-stage alerts are counted "
        "separately and must not be mixed into strict in-stage recall.",
    ]
    out.with_suffix(".md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    print("\n".join(lines))
    print(f"[ok] wrote {out.with_suffix('.md')}")


if __name__ == "__main__":
    main()
