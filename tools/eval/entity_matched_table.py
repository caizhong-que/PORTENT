"""Entity-level operating table at matched alert volume, for comparison with
ORTHRUS's Table 4 (USENIX Security 2025).

ORTHRUS reports one decision per **entity** over the whole E3-CADETS node
universe (268k nodes, 68 malicious) and flags 48 nodes in total (25 TP, 23 FP,
P=0.52, MCC=0.44). Precision at that scale is largely a function of how few
alerts are emitted - their own table shows every baseline that emits orders of
magnitude more alerts sitting at P=0.00 - so the only fair comparison is at
matched alert volume.

This script builds the same unit for PORTENT: per-entity score = max over the
entity's windows, one label per entity, and reports TP/FP/FN/TN, P, R, F1 and
MCC at a sweep of alert budgets, per day and pooled over the three CADETS days.
It also reports the budget that matches ORTHRUS's alert *rate*.

Provenance caveat printed with the table: the three runs do not all come from
the same code revision (4/12 is today's `agg12_mean`; 4/06 and 4/13 are the
released August runs and only carry `final_score`).

Usage:
  python tools/eval/entity_matched_table.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

# (day, run dir, score column available in that run)
RUNS = {
    "4/06": "outputs/cadets_attack06_15s_full/cadets_seed17_flashrt_rep",
    "4/12": "outputs/agg12_mean/cadets_seed17_flashrt_rep",
    "4/13": "outputs/cadets_attack13_15s_full/cadets_seed17_flashrt_rep",
}
# 4/06 also has a current-code run, which does carry base_score.
RUNS_ALT = {
    "4/06": "outputs/cadets_attack06_15s_ctrl/cadets_seed17_flashrt_rep",
}

BUDGETS = (10, 25, 48, 100, 300, 1000)
# ORTHRUS E3-CADETS: 48 alerts over 268,091 nodes -> 1.79e-4 of the universe.
ORTHRUS_ROW = {"TP": 25, "FP": 23, "TN": 268000, "FN": 43,
               "precision": 0.52, "mcc": 0.44, "alerts": 48,
               "universe": 268091, "positives": 68}


def _entity_table(run: str, score_col: str) -> pd.DataFrame:
    have = set(pq.ParquetFile(Path(run) / "predictions.parquet")
               .schema_arrow.names)
    cols = ["entity", "window_idx", "label"]
    use = score_col if score_col in have else "final_score"
    cols.append(use)
    df = pd.read_parquet(Path(run) / "predictions.parquet", columns=cols)
    g = df.groupby("entity").agg(score=(use, "max"), label=("label", "max"),
                                 n_win=("window_idx", "count"))
    g["score_col"] = use
    return g


def _at_budget(y: np.ndarray, s: np.ndarray, n_alerts: int) -> dict:
    n_alerts = int(min(max(n_alerts, 1), len(s)))
    cut = np.partition(s, -n_alerts)[-n_alerts]
    pred = (s >= cut).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    denom = np.sqrt(float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))
    mcc = ((tp * tn - fp * fn) / denom) if denom > 0 else 0.0
    p = tp / max(1, tp + fp)
    r = tp / max(1, tp + fn)
    return {"alerts": int(pred.sum()), "TP": tp, "FP": fp, "FN": fn, "TN": tn,
            "precision": round(p, 4), "recall": round(r, 4),
            "f1": round(2 * p * r / max(1e-12, p + r), 4),
            "mcc": round(float(mcc), 4)}


def main() -> None:
    frames = {}
    print("[provenance]")
    for day, run in RUNS.items():
        g = _entity_table(run, "base_score")
        frames[day] = g
        print(f"  {day}: {run}  score={g['score_col'].iloc[0]}  "
              f"entities={len(g):,} positives={int(g['label'].sum())}")
    for day, run in RUNS_ALT.items():
        g = _entity_table(run, "base_score")
        frames[f"{day} (current-code ctrl)"] = g
        print(f"  {day} ctrl: {run}  score={g['score_col'].iloc[0]}  "
              f"entities={len(g):,} positives={int(g['label'].sum())}")

    out = {}
    oracle_rate = ORTHRUS_ROW["alerts"] / ORTHRUS_ROW["universe"]
    print(f"\nORTHRUS alert rate = {oracle_rate * 100:.4f}% of the universe "
          f"({ORTHRUS_ROW['alerts']} / {ORTHRUS_ROW['universe']:,}, "
          f"P={ORTHRUS_ROW['precision']}, MCC={ORTHRUS_ROW['mcc']})")

    for name, g in frames.items():
        y = (g["label"] >= 1).astype(int).to_numpy()
        s = g["score"].to_numpy(dtype=float)
        universe = len(g)
        rate_budget = max(1, int(round(oracle_rate * universe)))
        budgets = sorted(set(list(BUDGETS) + [rate_budget]))
        rows = {}
        print(f"\n=== {name}: {universe:,} entities, {int(y.sum())} positive "
              f"(prevalence {y.mean() * 100:.4f}%), score="
              f"{g['score_col'].iloc[0]} ===")
        print(f"{'alerts':>8} {'TP':>5} {'FP':>7} {'TN':>8} {'FN':>5} "
              f"{'P':>7} {'R':>7} {'F1':>7} {'MCC':>7}")
        for b in budgets:
            rec = _at_budget(y, s, b)
            rows[b] = rec
            tag = "  <- ORTHRUS alert rate" if b == rate_budget else ""
            print(f"{rec['alerts']:>8} {rec['TP']:>5} {rec['FP']:>7} "
                  f"{rec['TN']:>8} {rec['FN']:>5} {rec['precision']:>7.3f} "
                  f"{rec['recall']:>7.3f} {rec['f1']:>7.3f} {rec['mcc']:>7.3f}{tag}")
        out[name] = {"entities": universe, "positives": int(y.sum()),
                     "score_col": g["score_col"].iloc[0],
                     "alert_rate_budget": rate_budget, "rows": rows}

    # Pooled over the three CADETS days, merging entities across days the way
    # ORTHRUS pools the whole dataset's node universe. Only `final_score` is
    # available on all three runs, so the pooled row must use it - mixing
    # `base_score` (4/12) with `final_score` (4/06, 4/13) would pool scores
    # that are not on a common scale.
    pooled = pd.concat(
        [_entity_table(RUNS[d], "final_score").assign(day=d)
         for d in ("4/06", "4/12", "4/13")]
    ).groupby(level=0).agg(score=("score", "max"), label=("label", "max"),
                           n_win=("n_win", "sum"))
    y = (pooled["label"] >= 1).astype(int).to_numpy()
    s = pooled["score"].to_numpy(dtype=float)
    universe = len(pooled)
    rate_budget = max(1, int(round(oracle_rate * universe)))
    print(f"\n=== POOLED 4/06+4/12+4/13 (final_score): {universe:,} entities, "
          f"{int(y.sum())} positive ===")
    print(f"{'alerts':>8} {'TP':>5} {'FP':>7} {'TN':>8} {'FN':>5} "
          f"{'P':>7} {'R':>7} {'F1':>7} {'MCC':>7}")
    rows = {}
    for b in sorted(set(list(BUDGETS) + [rate_budget])):
        rec = _at_budget(y, s, b)
        rows[b] = rec
        tag = "  <- ORTHRUS alert rate" if b == rate_budget else ""
        print(f"{rec['alerts']:>8} {rec['TP']:>5} {rec['FP']:>7} "
              f"{rec['TN']:>8} {rec['FN']:>5} {rec['precision']:>7.3f} "
              f"{rec['recall']:>7.3f} {rec['f1']:>7.3f} {rec['mcc']:>7.3f}{tag}")
    print(f"\n[ORTHRUS Table 4, for reference] alerts={ORTHRUS_ROW['alerts']} "
          f"TP={ORTHRUS_ROW['TP']} FP={ORTHRUS_ROW['FP']} "
          f"TN={ORTHRUS_ROW['TN']:,} FN={ORTHRUS_ROW['FN']} "
          f"P={ORTHRUS_ROW['precision']} MCC={ORTHRUS_ROW['mcc']}")
    out["pooled_three_days"] = {"entities": universe,
                                "positives": int(y.sum()),
                                "alert_rate_budget": rate_budget,
                                "rows": rows}
    out["orthrus_reference"] = ORTHRUS_ROW
    Path("outputs/_audit/entity_matched_table.json").write_text(
        json.dumps(out, indent=1), encoding="utf-8")
    print("\n[saved] outputs/_audit/entity_matched_table.json")


if __name__ == "__main__":
    main()
