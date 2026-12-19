"""Multi-level evaluation for metrics.json (node / window / entity).

The primary (node-level) metrics live at the top level of ``metrics.json``.
This module adds the two aggregate views:

- window-level: each WINDOW is one instance (aggregate its node scores);
  the label is positive iff any node-window in the window is malicious.
- entity-level: each ENTITY (provenance node id) is one instance (aggregate
  its scores across all windows); the label is positive iff the entity is
  malicious in any window.

For every aggregation method we report AUROC / AUPRC, oracle F1 (diagnostic,
best threshold on the evaluated instances), threshold metrics at the node
threshold ``theta``, the positive rate, and the flag-all F1 baseline that
puts prevalence-capped F1 values in perspective.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, precision_recall_curve,
                             roc_auc_score)


def _ranking(y: np.ndarray, s: np.ndarray) -> dict:
    out = {}
    if len(y) == 0:
        out["auroc"] = out["auprc"] = float("nan")
        out["oracle_f1"] = out["oracle_precision"] = out[
            "oracle_recall"] = 0.0
        return out
    if y.sum() and y.sum() < len(y):
        out["auroc"] = float(roc_auc_score(y, s))
        out["auprc"] = float(average_precision_score(y, s))
    else:
        out["auroc"] = out["auprc"] = float("nan")
    p, r, _ = precision_recall_curve(y, s)
    f1s = 2 * p * r / (p + r + 1e-12)
    i = int(np.argmax(f1s))
    out["oracle_f1"] = float(f1s[i])
    out["oracle_precision"] = float(p[i])
    out["oracle_recall"] = float(r[i])
    return out


def aggregate_scores(df: pd.DataFrame, group_key: str, method: str,
                     theta: float = 0.99) -> pd.DataFrame:
    """Aggregate node-window scores to a window/entity level."""
    g = df.groupby(group_key)
    if method == "max":
        score = g["final_score"].max()
    elif method in ("top2", "top3"):
        # Mean of the k largest window scores. The entity head is a max over
        # windows, which on a sum-of-log score can be carried by one window;
        # averaging the top 2 is a small shrinkage that measured better than
        # `max` on all three CADETS days (v5_offline_optimizations.md).
        k = int(method[3:])
        score = g["final_score"].apply(
            lambda v: float(np.mean(np.sort(v.to_numpy())[-k:])))
    elif method == "p95":
        score = g["final_score"].quantile(0.95)
    elif method == "sum":
        score = g["final_score"].sum()
    elif method == "alert_count":
        pred = (df["final_score"] > theta).astype(int)
        score = pred.groupby(df[group_key]).sum()
    elif method == "combo":
        r = df.groupby("window_idx")["final_score"].rank(
            method="first", ascending=False
        )
        n = df.groupby("window_idx")["final_score"].transform("count")
        df = df.assign(
            _rank_ratio=((r - 1) / (n - 1)).fillna(0.5)
        )
        p95r = df.groupby(group_key)["_rank_ratio"].quantile(0.95)
        cnt = df.groupby(group_key).size()
        score = (1 - p95r) * np.log1p(cnt)
    else:
        raise ValueError(f"unknown aggregation '{method}'")
    label = g["label"].max()
    return pd.DataFrame({"score": score, "label": label}).sort_index()


def level_eval(df: pd.DataFrame, group_key: str, method: str,
               theta: float) -> dict:
    """Evaluate one aggregation level (window or entity)."""
    agg = aggregate_scores(df, group_key, method, theta=theta)
    y = agg["label"].to_numpy(dtype=np.float64)
    s = agg["score"].to_numpy(dtype=np.float64)
    out = _ranking(y, s)
    out["n"] = int(len(agg))
    out["n_positive"] = int(y.sum())
    out["positive_rate"] = float(y.mean())
    p_all = float(y.mean())
    out["flag_all_f1"] = 2 * p_all / (1 + p_all)
    pred = (s > theta).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    out["theta_f1"] = 2 * tp / max(1, 2 * tp + fp + fn)
    out["theta_precision"] = tp / max(1, tp + fp)
    out["theta_recall"] = tp / max(1, tp + fn)
    out["theta_alerts"] = int(pred.sum())
    return out


def multi_level_metrics(pred_df: pd.DataFrame, theta: float,
                        persist_min_n: int | None = None) -> dict:
    """Node / window / entity metric groups for metrics.json."""
    y = pred_df["label"].to_numpy(dtype=np.float64)
    s = pred_df["final_score"].to_numpy(dtype=np.float64)
    node = _ranking(y, s)
    pred = (s > theta).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    node["n_instances"] = int(len(pred_df))
    node["n_positive"] = int(y.sum())
    node["positive_rate"] = float(y.mean())
    node["theta_f1"] = 2 * tp / max(1, 2 * tp + fp + fn)
    node["theta_precision"] = tp / max(1, tp + fp)
    node["theta_recall"] = tp / max(1, tp + fn)
    node["theta_alerts"] = int(pred.sum())

    out = {
        "node_level": node,
        "window_level": {
            m: level_eval(pred_df, "window_idx", m, theta)
            for m in ("max", "p95", "sum")
        },
        "entity_level": {
            m: level_eval(pred_df, "entity", m, theta)
            for m in ("max", "top2", "sum", "alert_count", "combo")
        },
    }
    if "rcal" in pred_df.columns:
        out["residual"] = residual_metrics(pred_df)
        if persist_min_n is not None and persist_min_n > 0:
            out["persistence"] = {
                "entity_level": {
                    f"rcal_sum_n{persist_min_n}": persistence_entity_metrics(
                        pred_df, persist_min_n)
                }
            }
    return out


def persistence_entity_metrics(pred_df: pd.DataFrame, min_n: int) -> dict:
    """Entity-level view gated by a minimum-activity (persistence) filter.

    Only entities observed in at least ``min_n`` windows are candidates for
    alerting; the alert set is the full filtered population ranked by rcal
    sum. This is the attribution-purity lever: one-off transient anomalies
    (short-lived high-residual noise) are suppressed, while persistent
    deviations -- the actual attack signature -- remain. Entities below the
    activity gate are treated as not alerted (TN when benign, FN when
    malicious), so recall is measured against ALL positives.
    """
    agg = (
        pred_df.assign(_r=pred_df["rcal"].fillna(0.0))
        .groupby("entity")
        .agg(n=("final_score", "size"),
             score=("_r", "sum"),
             label=("label", "max"))
    )
    cand = agg[agg["n"] >= min_n].copy()
    total = len(agg)
    total_pos = int((agg["label"] == 1).sum())
    ye = cand["label"].to_numpy(dtype=np.float64)
    se = cand["score"].to_numpy(dtype=np.float64)
    out = _ranking(ye, se)
    rk = cand["score"].rank(ascending=False, method="min").astype(int)
    tp = int(ye.sum())
    fp = len(cand) - tp
    fn = total_pos - tp
    tn = total - len(cand) - fn
    out["n"] = total
    out["n_candidates"] = int(len(cand))
    out["n_positive"] = total_pos
    out["positive_rate"] = float(total_pos / total) if total else 0.0
    out["precision"] = tp / max(1, tp + fp)
    out["recall"] = tp / max(1, tp + fn)
    out["f1"] = 2 * out["precision"] * out["recall"] / max(
        1e-12, out["precision"] + out["recall"])
    out["mcc"] = (
        (tp * tn - fp * fn)
        / np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
        if (tp + fp) and (tp + fn) and (tn + fp) and (tn + fn)
        else 0.0
    )
    out["alerts"] = int(len(cand))
    out["top25_positive"] = int((cand.loc[rk <= 25, "label"] == 1).sum())
    out["top50_positive"] = int((cand.loc[rk <= 50, "label"] == 1).sum())
    out["top100_positive"] = int((cand.loc[rk <= 100, "label"] == 1).sum())
    return out


def residual_metrics(pred_df: pd.DataFrame) -> dict:
    """Residual-component metrics (temporal deviation from own history).

    The temporal residual rcal is the strongest attack signal in this
    pipeline (node AUROC ~0.78, entity AUPRC ~0.41 vs 0.18 for the blended
    final score). Node level: rcal with a neutral 0.5 fill for windows
    without residual (rare/one-off entities, all benign in practice).
    Entity level: sum of rcal over eligible windows; entities without any
    residual default to 0. Theta metrics are omitted because the benign
    theta is calibrated on the blended final-score scale.
    """
    y = pred_df["label"].to_numpy(dtype=np.float64)
    r = pred_df["rcal"].astype(float)
    s = r.fillna(0.5).to_numpy(dtype=np.float64)
    node = _ranking(y, s)
    node["n_instances"] = int(len(pred_df))
    node["n_positive"] = int(y.sum())
    node["positive_rate"] = float(y.mean())

    agg = (
        pred_df.assign(_r=pred_df["rcal"].fillna(0.0))
        .groupby("entity")
        .agg(score=("_r", "sum"), label=("label", "max"))
        .sort_index()
    )
    ye = agg["label"].to_numpy(dtype=np.float64)
    se = agg["score"].to_numpy(dtype=np.float64)
    ent = _ranking(ye, se)
    rk = agg["score"].rank(ascending=False, method="min").astype(int)
    ent["n"] = int(len(agg))
    ent["n_positive"] = int(ye.sum())
    ent["positive_rate"] = float(ye.mean())
    ent["top50_positive"] = int((agg.loc[rk <= 50, "label"] == 1).sum())
    ent["top100_positive"] = int((agg.loc[rk <= 100, "label"] == 1).sum())
    ent["top500_positive"] = int((agg.loc[rk <= 500, "label"] == 1).sum())
    return {"node_level": node, "entity_level": {"rcal_sum": ent}}
