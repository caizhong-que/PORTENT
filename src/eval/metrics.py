"""Evaluation metrics (Section 5.6). Labels enter ONLY here."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (average_precision_score, roc_auc_score,
                             precision_recall_fscore_support)


def ranking_metrics(scores: np.ndarray, labels: np.ndarray) -> dict:
    out = {}
    if labels.sum() == 0 or labels.sum() == len(labels):
        out["auprc"] = float("nan")
        out["auroc"] = float("nan")
    else:
        out["auprc"] = float(average_precision_score(labels, scores))
        out["auroc"] = float(roc_auc_score(labels, scores))
    return out


def threshold_metrics(scores: np.ndarray, labels: np.ndarray,
                      theta: float, n_events: int,
                      host_hours: float) -> dict:
    pred = (scores > theta).astype(int)
    p, r, f1, _ = precision_recall_fscore_support(
        labels, pred, average="binary", zero_division=0)
    tn = int(((pred == 0) & (labels == 0)).sum())
    fp = int(((pred == 1) & (labels == 0)).sum())
    fpr = fp / max(1, (fp + tn))
    n_alerts = int(pred.sum())
    return {
        "precision": float(p), "recall": float(r), "f1": float(f1),
        "fpr": float(fpr),
        "fp_per_million_events": fp / max(1, n_events) * 1e6,
        "alerts_per_host_hour": n_alerts / max(1e-9, host_hours),
        "n_alerts": n_alerts, "false_positives": fp,
    }


def detection_delay(pred_records, label_stages) -> dict:
    """Strict in-stage detection delay, with pre-stage warnings reported separately."""
    delays = []
    early_leads = []
    undetected = 0
    detected = 0
    for stage in label_stages:
        t_start = float(
            stage.get("t_start", stage.get("t_first_event", 0.0))
        )
        t_end = float(stage.get("t_end", float("inf")))
        first_end = None
        first_early = None
        for rec in pred_records:
            if rec["pred"] == 1 and rec["entity"] in stage["nodes"]:
                t = float(rec["t_end"])
                if t_start <= t <= t_end:
                    if first_end is None or t < first_end:
                        first_end = t
                elif t < t_start:
                    if first_early is None or t < first_early:
                        first_early = t
        if first_end is None:
            undetected += 1
        else:
            detected += 1
            delays.append(max(0.0, first_end - t_start))
        if first_early is not None:
            early_leads.append(t_start - first_early)
    delays_arr = np.array(delays) if delays else np.array([0.0])
    n_stages = max(1, len(label_stages))
    return {
        "stage_recall": detected / n_stages,
        "median_delay": float(np.median(delays_arr)) if delays else float("nan"),
        "p95_delay": float(np.percentile(delays_arr, 95)) if delays else float("nan"),
        "p99_delay": float(np.percentile(delays_arr, 99)) if delays else float("nan"),
        "time_to_first_detection": (
            float(np.min(delays_arr)) if delays else float("nan")
        ),
        "undetected_stages": undetected,
        "detected_stages": detected,
        "pre_stage_warning_stages": int(len(early_leads)),
        "median_pre_stage_lead": (
            float(np.median(early_leads)) if early_leads else float("nan")
        ),
    }
