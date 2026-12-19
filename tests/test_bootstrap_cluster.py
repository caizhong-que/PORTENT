"""Tests for the paired cluster bootstrap (tools/eval/bootstrap_ci.py)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from tools.eval.bootstrap_ci import bootstrap_diff, load_units, roc_pr


def _synthetic(n_entities: int = 120, n_windows: int = 12, seed: int = 0):
    """Clustered data: one label and one score offset per entity."""
    rng = np.random.default_rng(seed)
    entity_label = (rng.random(n_entities) < 0.15).astype(int)
    entity_effect = rng.normal(0.0, 0.35, size=n_entities)
    rows = []
    for e in range(n_entities):
        for w in range(n_windows):
            score = (
                entity_effect[e]
                + 0.25 * entity_label[e]
                + rng.normal(0.0, 0.05)
            )
            rows.append((f"e{e}", w, entity_label[e], score))
    df = pd.DataFrame(rows, columns=["entity", "window_idx", "label", "final_score"])
    df["host"] = "h"
    return df


def test_fast_metrics_match_sklearn_on_ties():
    rng = np.random.default_rng(1)
    n = 1500
    y = (rng.random(n) < 0.3).astype(int)
    s = rng.integers(0, 20, size=n).astype(float)     # heavy ties
    auc, ap = roc_pr(y, s)
    assert abs(auc - roc_auc_score(y, s)) < 1e-9
    assert abs(ap - average_precision_score(y, s)) < 1e-9


def test_cluster_bootstrap_is_wider_than_iid():
    base = _synthetic(seed=2)
    alt = base.copy()
    # alt differs only by a small per-window perturbation
    rng = np.random.default_rng(3)
    alt["final_score"] = base["final_score"] + rng.normal(0.0, 0.01, len(base))

    keys = ["window_idx", "host", "entity"]
    iid = bootstrap_diff(base, alt, n_boot=200, seed=1, cluster="iid",
                         keys=keys)
    clu = bootstrap_diff(base, alt, n_boot=200, seed=1, cluster="entity",
                         keys=keys)
    # identical point estimate, different uncertainty
    assert abs(iid["auprc_diff"] - clu["auprc_diff"]) < 1e-12
    assert clu["n_clusters"] == base["entity"].nunique()
    assert iid["n_clusters"] == len(base)
    iid_width = iid["auprc_diff_ci"][1] - iid["auprc_diff_ci"][0]
    clu_width = clu["auprc_diff_ci"][1] - clu["auprc_diff_ci"][0]
    assert clu_width > iid_width


def test_paired_output_contract():
    base = _synthetic(seed=5)
    alt = _synthetic(seed=6)
    res = bootstrap_diff(base, alt, n_boot=200, seed=7, cluster="entity",
                         keys=["window_idx", "host", "entity"])
    for key in ("n_instances", "n_clusters", "auprc_diff", "auprc_ci",
                "auroc_diff", "auroc_ci", "base_auprc", "alt_auprc", "p"):
        assert key in res
    assert 0.0 <= res["p"] <= 1.0
    lo, hi = res["auprc_ci"]
    assert lo <= res["auprc_diff"] <= hi


def test_node_top2_aggregation(tmp_path):
    frame = pd.DataFrame({
        "window_idx": [0, 1, 2, 3],
        "host": ["h"] * 4,
        "entity": ["e"] * 4,
        "final_score": [1.0, 5.0, 3.0, 2.0],
        "label": [0, 1, 0, 0],
    })
    path = tmp_path / "predictions.parquet"
    frame.to_parquet(path, index=False)
    row = load_units(path, unit="node_top2", stream="day").iloc[0]
    assert row["final_score"] == 4.0
    assert row["label"] == 1
