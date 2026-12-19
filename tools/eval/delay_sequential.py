"""Time-to-detection under a sequential (streaming) rule vs the shipped rule.

The reviewer's real-time objection has two halves: per-window latency
(`tools/analysis/time_profile.py` / the online-efficiency table) and
time-to-alert. `src/eval/metrics.py::detection_delay` measures the latter per
attack *stage*: the end of the first window that flags any node of the stage,
minus the stage's first malicious event. The paper reports medians of 45-106
minutes on CADETS/THEIA.

This script measures the same thing per *entity* under matched alert budgets
(alerts are the budget in an online deployment, and a shorter delay bought with
more alerts is not a win):

  threshold : alert when score > theta, the shipped benign-calibrated rule
  top_budget: alert the N highest-scoring node--windows in the whole stream
  top_per_window: alert the k highest-scoring nodes of each window, k chosen
                  to spend the same alert budget

All three are scored on the released `predictions.parquet` - no retraining.
`theta` is the benign-calibrated threshold recorded in each `metrics.json`.

Delays are reported in seconds and in windows (L_w = 15 s).

Usage:
  python tools/eval/delay_sequential.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

L_W = 15.0

RUNS = {
    "cadets_06": "outputs/cadets_attack06_15s_full/cadets_seed17_flashrt_rep",
    "cadets_12": "outputs/cadets_attack12_15s_full/cadets_seed17_flashrt_rep",
    "cadets_13": "outputs/cadets_attack13_15s_full/cadets_seed17_flashrt_rep",
    "theia_firefox": "outputs/theia_firefox_15s/theia_seed17_flashrt_rep",
    "theia_browser": "outputs/theia_browser_15s/theia_seed17_flashrt_rep",
    "clearscope": "outputs/clearscope_e3/clearscope_seed17_flashrt_rep",
}


def _evaluate(df: pd.DataFrame, alarm: np.ndarray, onset: dict) -> dict:
    """Delay from an entity's first malicious window to its first alarm."""
    delays, undetected = [], 0
    n_alerts = int(alarm.sum())
    for entity, first in onset.items():
        sub = df[df["entity"] == entity]
        idx = sub.index.to_numpy()
        cols = sub["window_idx"].to_numpy()
        ok = (cols >= first) & alarm[idx]
        if not ok.any():
            undetected += 1
            continue
        t_alert = cols[ok].min()
        delays.append((t_alert - first) * L_W)
    return {
        "n_alerts": n_alerts,
        "attack_entities": len(onset),
        "detected": len(delays),
        "undetected": undetected,
        "median_delay_s": float(np.median(delays)) if delays else None,
        "p90_delay_s": float(np.percentile(delays, 90)) if delays else None,
        "median_delay_windows": (
            float(np.median(delays) / L_W) if delays else None
        ),
    }


def run(name: str, folder: str) -> dict | None:
    p = Path(folder)
    pred = p / "predictions.parquet"
    if not pred.exists():
        return None
    theta = json.loads((p / "metrics.json").read_text(encoding="utf-8"))["threshold"]
    df = pd.read_parquet(
        pred, columns=["window_idx", "entity", "final_score", "label"]
    ).sort_values(["entity", "window_idx"]).reset_index(drop=True)

    pos = df[df["label"] == 1]
    onset = pos.groupby("entity")["window_idx"].min().to_dict()
    if not onset:
        return None

    out = {"theta": float(theta), "rows": int(len(df))}

    # Shipped rule.
    alarm = (df["final_score"] > theta).to_numpy()
    out["threshold_rule"] = _evaluate(df, alarm, onset)

    # Budget-matched rules. The budget is the shipped rule's alert count, and
    # also the positive count, so the comparison is not trivially starved.
    n_windows = int(df["window_idx"].nunique())
    budgets = sorted({
        max(1, out["threshold_rule"]["n_alerts"]),
        max(1, len(onset)),
    })
    out["budget_rules"] = {}
    score = df["final_score"].to_numpy()
    for budget in budgets:
        # Rule A: global top-`budget` node-windows by score.
        cut = np.partition(score, -budget)[-budget] if budget < len(score) else -np.inf
        a_top = score >= cut
        # Rule B: top-`k` of each window, k = ceil(budget / n_windows).
        k = max(1, int(np.ceil(budget / max(1, n_windows))))
        a_win = np.zeros(len(df), dtype=bool)
        for _w, sub in df.groupby("window_idx", sort=False):
            idx = sub.index.to_numpy()
            vals = sub["final_score"].to_numpy()
            if len(vals) <= k:
                a_win[idx] = True
            else:
                thr = np.partition(vals, -k)[-k]
                a_win[idx] = vals >= thr
        out["budget_rules"][budget] = {
            "global_top": _evaluate(df, a_top, onset),
            "top_k_per_window": {**_evaluate(df, a_win, onset), "k": k},
        }
    return out


def main() -> None:
    results = {}
    for name, folder in RUNS.items():
        r = run(name, folder)
        if r:
            results[name] = r
            t = r["threshold_rule"]
            print(
                f"[ok] {name}: theta det {t['detected']}/{t['attack_entities']} "
                f"median {t['median_delay_s']}s alerts {t['n_alerts']}"
            )
            for budget, rules in r["budget_rules"].items():
                g = rules["global_top"]
                w = rules["top_k_per_window"]
                print(
                    f"     budget {budget}: global-top det {g['detected']}/"
                    f"{g['attack_entities']} median {g['median_delay_s']}s | "
                    f"top-{w['k']}/window det {w['detected']}/"
                    f"{w['attack_entities']} median {w['median_delay_s']}s"
                )
    dst = Path("outputs/_audit/delay_sequential.json")
    dst.write_text(json.dumps(results, indent=1), encoding="utf-8")
    print(f"[saved] {dst}")


if __name__ == "__main__":
    main()
