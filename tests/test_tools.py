"""Tests for the statistics and aggregation tools (Section 5.6 / Tables)."""
from __future__ import annotations

import json
import statistics
from pathlib import Path

import numpy as np
import pandas as pd

from tools.aggregate_runs import load_runs, summarize
from tools.bootstrap_ci import bootstrap_diff, holm_correct


def _write_run(runs_dir: Path, dataset: str, seed: int, tag: str,
               metrics: dict) -> Path:
    d = runs_dir / f"{dataset}_seed{seed}{tag}"
    d.mkdir(parents=True, exist_ok=True)
    path = d / "metrics.json"
    path.write_text(json.dumps(metrics), encoding="utf-8")
    return path


def test_aggregate_runs_mean_sd(tmp_path):
    runs_dir = tmp_path / "runs"
    for seed in (17, 29, 41):
        _write_run(
            runs_dir, "cadets", seed, "",
            {
                "auprc": 0.1 + seed / 1000,
                "auroc": 0.9,
                "delay": {"median_delay": float(seed)},
                "efficiency": {"throughput_events_per_s": 1000.0 + seed},
            },
        )
    runs = load_runs(runs_dir, "cadets", "", [17, 29, 41])
    assert set(runs) == {17, 29, 41}
    summary = dict(
        (key, (mean, sd)) for key, mean, sd in summarize(runs)
    )
    assert abs(summary["auprc"][0] - 0.129) < 1e-9
    assert abs(
        summary["auprc"][1]
        - statistics.stdev([0.117, 0.129, 0.141])
    ) < 1e-9
    assert abs(summary["delay_median_delay"][0] - 29.0) < 1e-9
    assert "eff_throughput_events_per_s" in summary


def test_aggregate_missing_seed_warns(tmp_path, capsys):
    runs_dir = tmp_path / "runs"
    _write_run(runs_dir, "cadets", 17, "", {"auprc": 0.1})
    runs = load_runs(runs_dir, "cadets", "", [17, 29])
    assert set(runs) == {17}
    assert "missing runs for seeds: [29]" in capsys.readouterr().out


def test_bootstrap_paired_diff(tmp_path):
    rng = np.random.default_rng(0)
    n = 300
    key = pd.DataFrame({
        "window_idx": np.arange(n),
        "host": "h",
        "entity": [f"e{i}" for i in range(n)],
    })
    label = (rng.random(n) < 0.1).astype(int)
    base = key.copy()
    base["final_score"] = rng.random(n) + label * 0.2
    base["label"] = label
    alt = key.copy()
    alt["final_score"] = rng.random(n) + label * 0.6  # stronger signal
    alt["label"] = label
    res = bootstrap_diff(base, alt, n_boot=200, seed=1)
    assert res["n_instances"] == n
    assert res["auprc_diff"] > 0
    assert res["auprc_ci"][0] <= res["auprc_diff"] <= res["auprc_ci"][1]
    assert 0.0 <= res["p"] <= 1.0


def test_holm_correct():
    pvals = [0.001, 0.04, 0.5]
    adj = holm_correct(pvals)
    assert all(0.0 <= v <= 1.0 for v in adj)
    assert adj[0] == 0.003          # 3 * 0.001
    assert adj[1] == 0.08           # 2 * 0.04
    assert adj[2] == 0.5
    assert adj[0] <= adj[1] <= adj[2]
