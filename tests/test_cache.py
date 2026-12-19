from __future__ import annotations

import torch

from src.cache.signature import edge_descriptor, layer_signature
from src.cache.store import LayerwiseCache, cache_correctness


def test_layer_signature_is_order_invariant():
    terms = [
        (edge_descriptor("in", 1, 2, 3.0, 0.9), "sig-a"),
        (edge_descriptor("out", 4, 5, 6.0, 0.8), "sig-b"),
    ]
    a = layer_signature("cfg", 1, "prev", terms)
    b = layer_signature("cfg", 1, "prev", list(reversed(terms)))
    assert a == b


def test_cache_round_trip():
    cache = LayerwiseCache(2)
    rep = torch.zeros(4)
    cache.put(0, 0, "A", "s1", rep, 0)
    assert cache.lookup(0, 0, "A", "s1") is not None
    assert cache.lookup(0, 0, "A", "s2") is None


def test_cache_correctness():
    result = cache_correctness({"a": 1.0}, {"a": 1.0}, 1e-6)
    assert result["decision_preserving"] is True
