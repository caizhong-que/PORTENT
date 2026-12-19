"""Operating-point metrics (P/R/F1) and ADP: shipped vs neutral-imputation.

AUROC is invariant to the score thresholds, so the earlier offline analysis of
the residual fix said nothing about precision, recall, F1, ADP or the operating
point. This script measures those.

Two honest restrictions:

* theta is calibrated on the *benign* partitions, which are not in
  `predictions.parquet`. Offline we therefore compare at **matched alert
  counts** (the protocol's alert-budget framing) rather than at a re-fitted
  threshold. The queued `resfix` run gives the properly recalibrated point.
* ADP is threshold-free, so it can be computed exactly here. It uses the
  entity-max aggregation and the multi-stage definition (Bilot et al.) from
  `tools/eval/adp_multistage.py`, which is what the published ADP uses.

Usage:
  python tools/eval/prf_adp_compare.py
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from tools.eval.adp_multistage import (RUNS, first_ts, multi_stage_adp)

ALPHA = 0.5          # configs/forecast.alpha for every released run
BUDGET_FACTORS = (1, 4)


def _scores(df: pd.DataFrame) -> dict:
    base = df["base_score"].to_numpy(dtype=float)
    rcal = df["rcal"].to_numpy(dtype=float)
    elig = ~np.isnan(rcal)
    return {
        "shipped": df["final_score"].to_numpy(dtype=float),
        "neutral": np.where(
            elig, ALPHA * base + (1 - ALPHA) * rcal,
            ALPHA * base + (1 - ALPHA) * 0.5,
        ),
    }


def _prf(y: np.ndarray, score: np.ndarray, n_alerts: int) -> dict:
    """Precision / recall / F1 when the top `n_alerts` instances are flagged."""
    n_alerts = int(min(max(n_alerts, 1), len(score)))
    cut = np.partition(score, -n_alerts)[-n_alerts]
    pred = (score >= cut).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    p = tp / max(1, tp + fp)
    r = tp / max(1, tp + fn)
    f1 = 2 * p * r / max(1e-12, p + r)
    return {"alerts": int(pred.sum()), "tp": tp, "fp": fp,
            "precision": round(p, 4), "recall": round(r, 4),
            "f1": round(f1, 4)}


def _stage_of(df: pd.DataFrame, t_first: float, in_span: list) -> tuple:
    """Entity index -> tuple of stage ids, matching adp_multistage.py."""
    win_time = t_first + df["window_idx"].to_numpy() * 15.0
    g = df.groupby("entity").agg(label=("label", "max"))
    ent_idx = {e: k for k, e in enumerate(g.index)}
    e_stage: dict[int, set] = {}
    for ent, wt in zip(df["entity"], win_time):
        k = ent_idx.get(ent)
        if k is None:
            continue
        for s in in_span:
            if int(s["start_ns"]) / 1e9 <= wt <= int(s["end_ns"]) / 1e9:
                e_stage.setdefault(k, set()).add(s["id"])
    return {k: tuple(v) for k, v in e_stage.items()}


def main() -> None:
    out = {}
    pooled: dict[str, list] = {"shipped": [], "neutral": []}
    pooled_y, pooled_stage, stage_offset = [], {}, {}

    for name, (d, csv_path, stages_path, labels_path) in RUNS.items():
        df = pd.read_parquet(f"{d}/predictions.parquet")
        have = set(df.columns)
        if not {"base_score", "rcal"} <= have:
            print(f"[skip] {name}: no per-component columns")
            continue
        scores = _scores(df)
        t_first = first_ts(csv_path)
        stages = json.load(open(stages_path))
        w0, w1 = int(df["window_idx"].min()), int(df["window_idx"].max())
        t_lo, t_hi = t_first + w0 * 15.0, t_first + (w1 + 1) * 15.0
        in_span = [s for s in stages
                   if int(s["end_ns"]) / 1e9 >= t_lo
                   and int(s["start_ns"]) / 1e9 <= t_hi]

        y = df["label"].to_numpy()
        n_shipped = int((scores["shipped"] > json.load(
            open(f"{d}/metrics.json", encoding="utf-8"))["threshold"]).sum())
        rec = {"n_positive": int(y.sum()), "threshold_alerts": n_shipped,
               "stages_in_span": len(in_span), "budgets": {}}

        for factor in BUDGET_FACTORS:
            budget = max(1, n_shipped * factor)
            rec["budgets"][budget] = {
                rule: _prf(y, sc, budget) for rule, sc in scores.items()
            }

        # ADP: entity-max, multi-stage, same definition as the published number.
        g = df.groupby("entity").agg(label=("label", "max"))
        y_ent = (g["label"] >= 1).astype(int).to_numpy()
        e_stage = _stage_of(df, t_first, in_span)
        for rule, sc in scores.items():
            gm = df.assign(s=sc).groupby("entity").agg(s=("s", "max"))
            adp = multi_stage_adp(
                gm["s"].to_numpy(dtype=float), y_ent, e_stage, len(in_span)
            )
            rec[f"adp_{rule}"] = round(float(adp), 4)
        # single-stage ADP, which is what a one-attack-per-day run gives
        for rule, sc in scores.items():
            gm = df.assign(s=sc).groupby("entity").agg(s=("s", "max"))
            adp1 = multi_stage_adp(
                gm["s"].to_numpy(dtype=float), y_ent,
                {i: ("a",) for i in np.where(y_ent == 1)[0]}, 1,
            )
            rec[f"adp_single_{rule}"] = round(float(adp1), 4)

        out[name] = rec
        print(f"[ok] {name}: {json.dumps(rec)}")

        # accumulate for the pooled CADETS ADP
        if name.startswith("CADETS"):
            for s in in_span:
                stage_offset.setdefault(s["id"], len(stage_offset))
            off = len(pooled_y)
            gm_s = df.assign(s=scores["shipped"]).groupby("entity").agg(
                s=("s", "max"), label=("label", "max"))
            gm_n = df.assign(s=scores["neutral"]).groupby("entity").agg(
                s=("s", "max"))
            ent_idx = {e: k + off for k, e in enumerate(gm_s.index)}
            win_time = t_first + df["window_idx"].to_numpy() * 15.0
            for ent, wt in zip(df["entity"], win_time):
                k = ent_idx.get(ent)
                if k is None:
                    continue
                for s in in_span:
                    if int(s["start_ns"]) / 1e9 <= wt <= int(s["end_ns"]) / 1e9:
                        pooled_stage.setdefault(k, set()).add(
                            stage_offset[s["id"]])
            pooled_y.append((gm_s["label"] >= 1).astype(int).to_numpy())
            pooled["shipped"].append(gm_s["s"].to_numpy(dtype=float))
            pooled["neutral"].append(gm_n["s"].to_numpy(dtype=float))

    if pooled_y:
        Y = np.concatenate(pooled_y)
        stg = {k: tuple(v) for k, v in pooled_stage.items()}
        total = len(stage_offset)
        out["POOLED_CADETS"] = {
            "total_stages": total,
            "adp_shipped": round(float(multi_stage_adp(
                np.concatenate(pooled["shipped"]), Y, stg, total)), 4),
            "adp_neutral": round(float(multi_stage_adp(
                np.concatenate(pooled["neutral"]), Y, stg, total)), 4),
        }
        print(f"[pooled] {json.dumps(out['POOLED_CADETS'])}")

    with open("outputs/_audit/prf_adp_compare.json", "w",
              encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    print("[saved] outputs/_audit/prf_adp_compare.json")


if __name__ == "__main__":
    main()
