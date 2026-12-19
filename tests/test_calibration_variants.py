from __future__ import annotations

import numpy as np
import pandas as pd

from tools.eval.calibration_variants import make_scores


def test_observed_rules_use_available_count_but_fisher_uses_fixed_j():
    raw = pd.DataFrame({
        "window_idx": [1, 1],
        "host": ["h", "h"],
        "entity": ["A", "B"],
        "a": [0.0, 10.0],
        "b": [0.0, np.nan],
    })
    benign = pd.DataFrame({
        "a": np.arange(21, dtype=float),
        "b": np.arange(21, dtype=float),
    })

    out = make_scores(raw, ["a", "b"], benign)

    assert out.loc[1, "available_count"] == 1
    # Benign medians are 10 and IQR is 10, so both observed components for
    # row A contribute |0 - 10| / 10. Row B has one observed component and
    # therefore is divided by one rather than by the configured J=2.
    assert np.isclose(out.loc[0, "raw_standardized"], 1.0)
    assert np.isclose(out.loc[1, "raw_standardized"], 0.0)
    assert np.isfinite(out["fisher"]).all()


def test_midrank_prevents_maximum_tie_from_zero_tail_probability():
    raw = pd.DataFrame({
        "window_idx": [1, 1],
        "host": ["h", "h"],
        "entity": ["A", "B"],
        "a": [1.0, 1.0],
        "b": [1.0, 1.0],
    })
    benign = pd.DataFrame({
        "a": [1.0, 1.0, 1.0, 2.0],
        "b": [1.0, 1.0, 1.0, 2.0],
    })

    out = make_scores(raw, ["a", "b"], benign)

    # Each component has m=3 repeated maxima among N=4 references.
    # q=(m+1)/(N+1)=0.8, so the Fisher contribution is -log(0.8).
    assert np.allclose(out["fisher"], -np.log(0.8))
    assert np.isfinite(out["fisher"]).all()
