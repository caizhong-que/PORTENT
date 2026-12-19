"""Layerwise representation cache (Section 4.6) + correctness test.

Two cache policies are provided:
  - ``layerwise`` (proposed): a node's layer-l representation is reused only
    when its recursive dependency signature matches, i.e. the node's own
    layer-(l-1) signature, its incident edges, AND the layer-(l-1) signatures
    of all neighbors are unchanged.
  - ``onehop`` (control): the signature covers only the node's own layer-0
    inputs and its direct incident edges, ignoring recursive neighbor
    dependencies. This heuristic can return stale multi-layer representations
    and is used in Table 6 to demonstrate why an incomplete dependency test
    is unsafe.
"""
from __future__ import annotations

from dataclasses import dataclass
import time

import torch


@dataclass
class CacheEntry:
    signature: str
    rep: torch.Tensor
    window_idx: int


class LayerwiseCache:
    def __init__(self, n_layers: int, max_age_windows: int = 64):
        # key: (layer, mask_b, node) -> CacheEntry
        self.store: dict[tuple, CacheEntry] = {}
        self.n_layers = n_layers
        self.max_age = max_age_windows
        self.policy = "layerwise"
        self.stats = {f"L{l}_hit": 0 for l in range(n_layers + 1)}
        self.stats.update({f"L{l}_total": 0 for l in range(n_layers + 1)})
        self.stats["recomputed"] = 0
        self.stats["signature_time"] = 0.0
        self._last_window = 0
        self._last_sweep = -10**9

    def lookup(self, layer: int, mask_b: int, node: str, signature: str):
        self.stats[f"L{layer}_total"] += 1
        e = self.store.get((layer, mask_b, node))
        if e is not None and e.window_idx < self._last_window - self.max_age:
            del self.store[(layer, mask_b, node)]
            e = None
        if e is not None and e.signature == signature:
            self.stats[f"L{layer}_hit"] += 1
            return e.rep
        return None

    def put(self, layer, mask_b, node, signature, rep, window_idx):
        self.store[(layer, mask_b, node)] = CacheEntry(
            signature, rep.detach().cpu(), window_idx
        )
        self.stats["recomputed"] += 1

    def evict(self, current_window: int):
        # Lazy eviction: lookup() drops stale entries on access, and a full
        # sweep runs at most once every max_age windows, so the per-window
        # cost is O(1) instead of O(store size).
        self._last_window = max(self._last_window, current_window)
        if current_window - self._last_sweep >= self.max_age:
            cutoff = current_window - self.max_age
            stale = [k for k, e in self.store.items() if e.window_idx < cutoff]
            for k in stale:
                del self.store[k]
            self._last_sweep = current_window

    def hit_rates(self) -> dict:
        out = {}
        for l in range(self.n_layers + 1):
            tot = max(1, self.stats[f"L{l}_total"])
            out[f"L{l}_hit_rate"] = self.stats[f"L{l}_hit"] / tot
        return out

    def add_signature_time(self, seconds: float) -> None:
        self.stats["signature_time"] += seconds


class OneHopCache(LayerwiseCache):
    """One-hop heuristic reuse: ignores recursive neighbor dependencies.

    Layer-0 signatures are identical to the layerwise policy (they only depend
    on the node's own inputs). For layers >= 1 the signature drops the
    neighbor layer-(l-1) terms, so representations are reused whenever the
    node's own inputs and direct edges are unchanged -- even if a neighbor's
    representation changed. This intentionally over-approximates stability.
    """

    def __init__(self, n_layers: int, max_age_windows: int = 64):
        super().__init__(n_layers, max_age_windows)
        self.policy = "onehop"


class Layer0Cache(LayerwiseCache):
    """Cache only the layer-0 (sequence/attribute) representations.

    Layers >= 1 are always recomputed with the full vectorized scatter. This
    keeps the most expensive reuse (the per-node GRU encoding, which layer-0
    gating skips for unchanged nodes) without paying the per-window layer-1+
    signature machinery, which on dense windows can cost more than the GPU
    recompute it gates.
    """

    def __init__(self, n_layers: int, max_age_windows: int = 64):
        super().__init__(n_layers, max_age_windows)
        self.policy = "layer0"


def cache_correctness(cached_scores: dict, fresh_scores: dict,
                      eps_num: float, theta: float | None = None) -> dict:
    """Compute Delta_score, score agreement and prediction agreement.

    ``delta_score`` is the max |A_cache - A_fresh| over the compared
    instances. ``agreement``/``decision_preserving`` use the strict score
    tolerance ``eps_num``. When ``theta`` is given, prediction agreement is
    also reported: a cache that preserves every threshold decision is
    decision-preserving in the practical sense even if a rank-based
    calibrator moves a score by less than one rank step.
    """
    keys = set(cached_scores) & set(fresh_scores)
    if not keys:
        return {
            "delta_score": 0.0,
            "n_compared": 0,
            "agreement": 1.0,
            "decision_preserving": True,
            "prediction_agreement": 1.0,
            "n_prediction_flips": 0,
        }
    diffs = [abs(cached_scores[k] - fresh_scores[k]) for k in keys]
    delta = float(max(diffs))
    result = {
        "delta_score": delta,
        "n_compared": len(keys),
        "agreement": 1.0 if delta <= eps_num else 0.0,
        "decision_preserving": delta <= eps_num,
    }
    if theta is not None:
        flips = sum(
            1 for k in keys
            if (cached_scores[k] > theta) != (fresh_scores[k] > theta)
        )
        result["prediction_agreement"] = 1.0 - flips / max(1, len(keys))
        result["n_prediction_flips"] = flips
        result["decision_preserving"] = flips == 0 and delta <= eps_num
    return result
