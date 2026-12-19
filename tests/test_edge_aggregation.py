"""Collapsing identical edge rows must not change what the layer computes.

`_assemble_edges(aggregate=True)` merges rows that are identical in every
column that feeds the message - (focal, counter, direction, rel, attr, ts) -
and inside the same mask group, recording the multiplicity. Identical rows
produce identical messages, so a count-weighted mean over the merged rows
equals the mean over the originals. These tests pin both halves of that claim:
the multiset is preserved, and the reduction agrees.
"""
from __future__ import annotations

import numpy as np
import pytest
import torch

try:
    from torch_scatter import scatter
except ImportError:  # optional reference implementation
    scatter = None

from tests.test_edge_arrays_equivalence import B_G, _model, _window

KEYS = ("focal", "counter", "direction", "rel", "attr", "group")


def _keys(arr: dict) -> np.ndarray:
    return np.column_stack(
        [arr[k] for k in KEYS] + [arr["ts"].view(np.int32)]
    ).astype(np.int64)


def test_aggregation_is_a_multiset_compression():
    win = _window()
    plain = _model()
    plain.edge_aggregation = False
    agg = _model()
    agg.edge_aggregation = True
    nodes, idx, _ = plain._collect_nodes(win)
    t_ref = float(win.t_start)
    a = plain._edge_arrays(win, idx, B_G, t_ref)
    b = agg._edge_arrays(win, idx, B_G, t_ref)

    rows_a = int(a["focal"].size)
    rows_b = int(b["focal"].size)
    assert rows_b < rows_a, "aggregation did not remove any rows"
    assert int(b["count"].sum()) == rows_a, "counts must sum to the originals"
    assert np.all(b["count"] >= 1)

    uniq_a, cnt_a = np.unique(_keys(a), axis=0, return_counts=True)
    uniq_b, cnt_b = np.unique(_keys(b), axis=0, return_counts=True)
    assert np.array_equal(uniq_a, uniq_b)
    # `b` has one row per key by construction, so its rows are unique and the
    # multiplicities live in `b["count"]`. Sorting `b` by key and comparing
    # against the occurrence counts in `a` is the multiset-preservation test.
    order = np.lexsort(_keys(b).T[::-1])
    assert np.array_equal(b["count"][order], cnt_a)
    assert np.array_equal(cnt_b, np.ones_like(cnt_b))


def test_rows_stay_interleaved_after_aggregation():
    """Aggregating whole events keeps the (out, in) row pairing."""
    agg = _model()
    agg.edge_aggregation = True
    win = _window()
    nodes, idx, _ = agg._collect_nodes(win)
    b = agg._edge_arrays(win, idx, B_G, float(win.t_start))
    d = b["direction"]
    assert d.size % 2 == 0
    assert int(d[0::2].sum()) == 0
    assert int(d[1::2].sum()) == d.size // 2
    assert np.array_equal(b["count"][0::2], b["count"][1::2])


@pytest.mark.skipif(
    scatter is None,
    reason="requires the optional torch-scatter package",
)
@pytest.mark.parametrize("agg_mode", ["mean", "max", "last"])
def test_layer_update_agrees_with_and_without_aggregation(agg_mode):
    plain = _model()
    plain.agg = agg_mode
    plain.edge_aggregation = False
    agg = _model()
    agg.agg = agg_mode
    agg.edge_aggregation = True
    agg.load_state_dict(plain.state_dict())
    # _layer_update applies self.drop between the aggregate and W_m, so both
    # models have to be in eval mode or the comparison measures dropout noise.
    plain.eval()
    agg.eval()

    win = _window()
    nodes, idx, _ = plain._collect_nodes(win)
    n = len(nodes)
    torch.manual_seed(0)
    H = torch.randn(n, plain.hidden)

    outs = []
    for model in (plain, agg):
        (focal, counter, direction, rel, attr, ts,
         count) = model._edge_tensors(win, 0, idx, B_G, unmasked=True)
        node_max_ts = scatter(ts, focal, dim=0, dim_size=n, reduce="max")
        age = (node_max_ts[focal] - ts).clamp(min=0.0)
        omega = torch.exp(-model.gamma * age)
        outs.append(model._layer_update(
            0, H, focal, counter, direction, rel, attr, age, omega, n,
            paired=model._paired_edges, dir0=model._dir0, count=count,
        ))
    assert outs[0].shape == outs[1].shape
    assert torch.allclose(outs[0], outs[1], atol=1e-5)
