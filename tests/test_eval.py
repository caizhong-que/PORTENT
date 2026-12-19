from __future__ import annotations

import json

import numpy as np

from src.eval.metrics import detection_delay, threshold_metrics
from src.eval.protocol import LabelIndependentEvaluator, calibrate_threshold
from run import _load_labels_from_malicious_ids


def test_threshold_metrics_basic():
    out = threshold_metrics(
        np.array([0.9, 0.1, 0.8, 0.2]),
        np.array([1, 0, 1, 0]),
        0.5,
        n_events=100,
        host_hours=2.0,
    )
    assert out["precision"] == 1.0
    assert out["recall"] == 1.0


def test_evaluator_uses_stored_scores_then_labels():
    theta = calibrate_threshold([0.1, 0.2, 0.3], 0.5)
    evaluator = LabelIndependentEvaluator(theta, 0.5)
    scores = {("w", "h", "e1"): 0.9, ("w", "h", "e2"): 0.1}
    labels = {("w", "h", "e1"): 1, ("w", "h", "e2"): 0}
    out = evaluator.evaluate(
        scores, labels, n_events=10, host_hours=1.0,
        label_stages=[{
            "stage_id": "s1",
            "nodes": {"e1"},
            "t_first_event": 1.0,
            "host": "h",
        }],
        pred_context={
            ("w", "h", "e1"): {"t_end": 2.0, "host": "h", "entity": "e1"},
            ("w", "h", "e2"): {"t_end": 2.0, "host": "h", "entity": "e2"},
        },
    )
    assert out["n_instances"] == 2
    assert out["delay"]["stage_recall"] == 1.0


def test_legacy_uuid_list_labels(tmp_path):
    label_file = tmp_path / "cadets.json"
    label_file.write_text(
        json.dumps(["UUID-1", "UUID-2"]), encoding="utf-8"
    )
    stage_file = tmp_path / "attack_stages.json"
    stage_file.write_text(
        json.dumps([
            {
                "id": "s1",
                "start_ns": 1_000_000_000,
                "end_ns": 3_000_000_000,
            }
        ]),
        encoding="utf-8",
    )
    cfg = {
        "data": {
            "dataset": "cadets",
            "label_path": str(label_file),
            "attack_stages_path": str(stage_file),
        }
    }
    pred_context = {
        ("w0", "cadets", "UUID-1"): {
            "t_end": 2.0,
            "entity": "UUID-1",
        },
        ("w0", "cadets", "UUID-3"): {
            "t_end": 2.0,
            "entity": "UUID-3",
        },
    }
    labels, stages = _load_labels_from_malicious_ids(cfg, pred_context)
    assert labels == {("w0", "cadets", "UUID-1"): 1}
    assert stages[0]["stage_id"] == "s1"
    assert stages[0]["nodes"] == ["UUID-1"]
