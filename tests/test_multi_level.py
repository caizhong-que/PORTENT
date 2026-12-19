"""Tests for the multi-level evaluation added to metrics.json."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.eval.multi_level import (aggregate_scores, level_eval,
                                  multi_level_metrics)


def _df():
    return pd.DataFrame({
        "window_idx": [0, 0, 1, 1, 2, 2],
        "entity": ["A", "B", "A", "C", "B", "C"],
        "final_score": [0.9, 0.4, 0.8, 0.3, 0.7, 0.2],
        "label": [1, 0, 1, 0, 0, 0],
    })


def test_level_eval_keys_and_structure():
    df = _df()
    for group_key in ("window_idx", "entity"):
        out = level_eval(df, group_key, "sum", theta=0.5)
        for key in ("auroc", "auprc", "oracle_f1", "n", "n_positive",
                    "positive_rate", "flag_all_f1", "theta_f1",
                    "theta_alerts"):
            assert key in out, key


def test_multi_level_metrics_groups():
    out = multi_level_metrics(_df(), theta=0.5)
    assert set(out) == {"node_level", "window_level", "entity_level"}
    assert out["node_level"]["n_instances"] == 6
    assert out["node_level"]["n_positive"] == 2
    assert set(out["window_level"]) == {"max", "p95", "sum"}
    assert set(out["entity_level"]) == {
        "max", "top2", "sum", "alert_count", "combo"
    }
    # Window level: windows 0 and 1 are positive (2/3).
    assert out["window_level"]["sum"]["n_positive"] == 2
    assert abs(out["window_level"]["sum"]["positive_rate"] - 2 / 3) < 1e-9
    # Entity level: entities A and B are positive (2/3).
    assert out["entity_level"]["sum"]["n_positive"] == 1


def test_multi_level_metrics_residual_group():
    df = _df()
    df["rcal"] = [0.8, 0.1, 0.9, 0.2, 0.7, 0.3]
    out = multi_level_metrics(df, theta=0.5)
    assert "residual" in out
    res = out["residual"]
    assert set(res) == {"node_level", "entity_level"}
    assert set(res["entity_level"]) == {"rcal_sum"}
    for key in ("auroc", "auprc", "oracle_f1", "n", "n_positive",
                "positive_rate", "top50_positive", "top100_positive",
                "top500_positive"):
        assert key in res["entity_level"]["rcal_sum"], key


def test_persistence_entity_metrics_gate():
    df = _df()
    df["rcal"] = [0.8, 0.1, 0.9, 0.2, 0.7, 0.3]
    out = multi_level_metrics(df, theta=0.5, persist_min_n=2)
    p = out["persistence"]["entity_level"]["rcal_sum_n2"]
    # Entities A (score 1.7), B (0.8), C (0.5); only A is positive.
    assert p["n"] == 3
    assert p["n_candidates"] == 3
    assert p["n_positive"] == 1
    assert p["alerts"] == 3
    assert p["precision"] == pytest.approx(1 / 3)
    assert p["recall"] == 1.0
    assert p["top25_positive"] == 1
    # Gate that excludes the positive entity -> recall drops to 0.
    out2 = multi_level_metrics(df, theta=0.5, persist_min_n=3)
    p2 = out2["persistence"]["entity_level"]["rcal_sum_n3"]
    assert p2["n_candidates"] == 0
    assert p2["precision"] == 0.0
    assert p2["recall"] == 0.0
    assert p2["f1"] == 0.0


def test_aggregate_methods():
    df = _df()
    assert float(aggregate_scores(df, "window_idx", "max").loc[0, "score"]) \
        == 0.9
    assert float(aggregate_scores(df, "entity", "sum").loc["A", "score"]) \
        == pytest.approx(1.7)
    assert float(aggregate_scores(
        df, "entity", "alert_count", theta=0.5
    ).loc["A", "score"]) == 2
    combo = aggregate_scores(df, "entity", "combo")
    assert np.isfinite(combo["score"]).all()
