"""Label-Independent Evaluator (Section 5.3).

Threshold is the (1-eta)-quantile of BENIGN score-calibration final scores.
Test scores are computed and STORED first; labels are loaded and applied only
in `evaluate`, after all scores exist. This class refuses to expose labels to
any earlier stage.
"""
from __future__ import annotations

import numpy as np

from . import metrics


def calibrate_threshold(benign_final_scores: list[float], eta: float) -> float:
    """theta = Quantile_{1-eta}(D_final^ben). Benign only."""
    arr = np.asarray(benign_final_scores, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("Empty benign score-calibration set; cannot threshold.")
    return float(np.quantile(arr, 1.0 - eta))


class LabelIndependentEvaluator:
    def __init__(self, theta: float, eta: float):
        self.theta = theta
        self.eta = eta

    def evaluate(self, stored_scores: dict, label_map: dict,
                 n_events: int, host_hours: float,
                 label_stages: list | None = None,
                 pred_context: dict | None = None) -> dict:
        """stored_scores: {key -> final_score} produced WITHOUT labels."""
        keys = list(stored_scores.keys())
        scores = np.array([stored_scores[k] for k in keys], dtype=np.float64)
        labels = np.array([int(label_map.get(k, 0)) for k in keys], dtype=int)

        result = {}
        result.update(metrics.ranking_metrics(scores, labels))
        result.update(metrics.threshold_metrics(
            scores, labels, self.theta, n_events, host_hours))
        result["threshold"] = self.theta
        result["eta"] = self.eta
        result["n_instances"] = len(keys)
        result["n_positive"] = int(labels.sum())

        if label_stages is not None and pred_context is not None:
            pred_records = []
            for k in keys:
                ctx = pred_context.get(k, {})
                pred_records.append({
                    "key": k,
                    "t_end": ctx.get("t_end", 0.0),
                    "pred": int(stored_scores[k] > self.theta),
                    "host": ctx.get("host", "<UNK>"),
                    "entity": ctx.get("entity", k[-1] if isinstance(k, tuple) else k),
                })
            result["delay"] = metrics.detection_delay(pred_records, label_stages)
        return result
