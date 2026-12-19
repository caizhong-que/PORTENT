"""Behavioral State and Benign Calibration (Section 4.4).

Implements TopMean_{K_a}, the empirical CDF calibration operator Cal_D, the
availability mask b, neutral imputation (0.5), the base score A^base, and the
state vector s = [z || b] (or s = z when ``include_mask`` is False).

The component set is configurable so controlled variants (Seq, Graph,
Seq+Graph, NodeType) can restrict which behavioral components enter the
state without changing the calibration machinery.
"""
from __future__ import annotations

import bisect
from dataclasses import dataclass
from typing import Iterable

import numpy as np

COMPONENTS = ["rel", "ctr", "time", "graph"]   # J = 4

#: How the calibrated components become the scalar ``A^base``.
#:
#: ``mean``
#:     The shipped rule: the equal-weight mean of the available ``z_j``. It
#:     assumes every component is oriented so that *large* is anomalous, which
#:     holds for ``graph``/``time`` but not for a third of the semantic block
#:     (`failure_rate` scores 0.24/0.28/0.29 across the three CADETS days,
#:     `family_repeat` 0.41/0.16/0.33), and it lets a degenerate component (one
#:     whose calibration is constant) contribute a fixed maximum to every node.
#: ``fisher_fixed``
#:     ``sum_j -log(2*min(z_j, 1-z_j)) / J``, missing components contributing 0.
#:     ``2*min(z, 1-z)`` is uniform under the benign null for *any* component, so
#:     the combination is a Fisher combination of marginal p-values; it is
#:     **exactly invariant under z -> 1-z**, which removes the orientation
#:     problem by construction; and dividing by the fixed ``J`` (rather than by
#:     the number available) keeps the availability channel out of the score.
COMBINE_MODES = ("mean", "fisher_fixed")


def top_mean(values: list[float], K_a: int) -> float | None:
    if not values:
        return None
    vals = sorted(values, reverse=True)
    k = min(K_a, len(vals))
    return float(np.mean(vals[:k]))


class BenignCalibrator:
    """Mid-rank empirical CDF over a benign reference.

    The mid-rank rule is

        (n_less + 0.5 * n_equal + 0.5) / (N + 1).

    Unlike the previous upper-rank ECDF, a value equal to the reference
    maximum retains the multiplicity of that value instead of always
    receiving 1.0.  In particular, a constant reference and a matching
    test value both map to 0.5.
    """

    def __init__(self, samples: list[float]):
        self.sorted = sorted(
            float(s) for s in samples if np.isfinite(float(s))
        )
        self.N = len(self.sorted)

    def __call__(self, x: float) -> float:
        if self.N == 0 or not np.isfinite(x):
            return 0.5
        n_less = bisect.bisect_left(self.sorted, x)
        n_equal = bisect.bisect_right(self.sorted, x) - n_less
        return (n_less + 0.5 * n_equal + 0.5) / (self.N + 1)

    def to_dict(self):
        return {"sorted": self.sorted}

    @classmethod
    def from_dict(cls, d):
        return cls(d["sorted"])


def midrank_ecdf(
    samples: np.ndarray,
    values: np.ndarray,
) -> np.ndarray:
    """Vectorized mid-rank empirical CDF against a finite reference.

    Missing reference and query values are ignored.  A query value equal to
    ``x`` receives the average rank of all reference values equal to ``x``.
    """
    ref = np.asarray(samples, dtype=np.float64)
    ref = np.sort(ref[np.isfinite(ref)])
    q = np.asarray(values, dtype=np.float64)
    if ref.size == 0:
        return np.full(q.shape, np.nan, dtype=np.float64)
    n_less = np.searchsorted(ref, q, side="left")
    n_equal = np.searchsorted(ref, q, side="right") - n_less
    rank = (n_less + 0.5 * n_equal + 0.5) / (ref.size + 1.0)
    return np.where(np.isfinite(q), rank, np.nan)


@dataclass
class NodeState:
    key: tuple                 # (window_idx, host, entity)
    t_end: float
    z: np.ndarray              # [J] calibrated component values
    b: np.ndarray              # [J] availability mask
    base: float                # A^base
    include_mask: bool = True

    @property
    def vec(self) -> np.ndarray:
        if self.include_mask:
            return np.concatenate([self.z, self.b])   # [2J]
        return self.z                                # [J]


def build_state(raw_components: dict[str, float | None],
                calibrators: dict[str, BenignCalibrator],
                key, t_end,
                components: Iterable[str] | None = None,
                include_mask: bool = True,
                base_weights: Iterable[float] | None = None,
                combine: str = "mean") -> NodeState:
    """Build s_{t,v} and A^base from raw component values (or None if missing).

    ``components`` selects the J components that participate in the state
    (default: all four). ``include_mask=False`` implements the No-Mask-State
    control: missing values are imputed to 0.5 with no availability indicator,
    so the state is z only.
    """
    comps = list(COMPONENTS) if components is None else list(components)
    J = len(comps)
    z = np.full(J, 0.5, dtype=np.float64)
    b = np.zeros(J, dtype=np.float64)
    for j, comp in enumerate(comps):
        val = raw_components.get(comp)
        if val is None:
            z[j] = 0.5
            b[j] = 0.0
        else:
            z[j] = calibrators[comp](val)
            b[j] = 1.0
    if combine not in COMBINE_MODES:
        raise ValueError(f"unknown combine mode {combine!r}")
    if combine == "fisher_fixed":
        p = 2.0 * np.minimum(z, 1.0 - z)
        ml = np.where(b > 0, -np.log(np.maximum(p, 1e-12)), 0.0)
        base = float(ml.sum() / J) if J > 0 else 0.0
    else:
        w = (
            np.asarray(list(base_weights), dtype=np.float64)
            if base_weights is not None else None
        )
        if w is not None:
            if w.shape[0] != J:
                raise ValueError(
                    f"base_weights length {w.shape[0]} != components {J}"
                )
            denom = float((b * w).sum())
            base = float((b * z * w).sum() / denom) if denom > 0 else 0.5
        else:
            denom = b.sum()
            base = float((b * z).sum() / denom) if denom > 0 else 0.5
    return NodeState(
        key=key, t_end=t_end, z=z, b=b, base=base,
        include_mask=include_mask,
    )
