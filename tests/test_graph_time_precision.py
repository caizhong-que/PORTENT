"""Regression test for the graph branch's timestamp precision.

Audit timestamps are absolute seconds since the epoch (~1.5e9). Their float32
ulp is 128 s, so casting them directly made every event inside the same
~2-minute block share one age: `age` became a multiple of 128 s, and with
THEIA's 300-s context horizon only three distinct ages existed. The graph
branch anchors timestamps to the window start, which makes the differences
exact; this test pins that down.
"""
from __future__ import annotations

import numpy as np

from src.common.types import Event
from src.data.vocab import Vocab
from src.data.windows import Window
from src.models.event_encoder import EventEncoder
from src.models.masked_graph import MaskedGraphPredictor

T0 = 1_523_435_282.304


def _model() -> MaskedGraphPredictor:
    vocab = Vocab()
    vocab.relation.add("READ")
    vocab.entity_type.add("PROCESS")
    vocab.entity_type.add("FILE")
    vocab.attr.add("")
    vocab.fit_buckets([], [1.0], 2, 2)
    vocab.freeze()
    return MaskedGraphPredictor(
        vocab, EventEncoder(vocab, 16, 2), 16, 16, 16, 2, 4, 2, 0.001
    )


def _window(offsets: list[float]) -> Window:
    events = [
        Event(src="P1", rel="READ", dst=f"F{i}", timestamp=T0 + dt, attr="",
              src_type="PROCESS", dst_type="FILE", host="h", order=i)
        for i, dt in enumerate(offsets)
    ]
    return Window(
        idx=0, t_start=T0, t_end=T0 + 15.0,
        cur_events=events, ctx_events=events,
        eval_nodes={"P1"} | {f"F{i}" for i in range(len(offsets))},
    )


def test_absolute_float32_timestamps_are_quantised():
    """Documents the defect the per-window origin fixes."""
    assert np.float32(T0) == np.float32(T0 + 15.0)
    assert float(np.float32(T0 + 60.0) - np.float32(T0)) == 128.0


def test_graph_ages_resolve_sub_window_offsets():
    offsets = [0.0, 3.0, 7.5]
    win = _window(offsets)
    model = _model()
    idx = {n: i for i, n in enumerate(["P1", "F0", "F1", "F2"])}

    rows = model._raw_edge_rows(win, idx, 4, False)
    ts = np.asarray(rows["ts"], dtype=np.float32)
    focal = np.asarray(rows["focal_idx"], dtype=np.int64)
    node_max = np.zeros(len(idx), dtype=np.float32)
    np.maximum.at(node_max, focal, ts)
    age = node_max[focal] - ts
    # Ages are measured against the newest incident edge (7.5 s), so P1's
    # three edges must be 7.5, 4.5 and 0 - i.e. the 3-s and 4.5-s gaps are
    # preserved. Under the epoch-origin cast all three collapsed to 0.
    p1_ages = sorted(round(float(a), 3) for a, f in zip(age, focal)
                     if f == idx["P1"])
    assert p1_ages == [0.0, 4.5, 7.5]
    assert len(set(p1_ages)) == len(offsets)


def test_edge_tensors_matches_raw_edge_rows():
    """The cached signature path and the scoring path must see the same ages."""
    win = _window([0.0, 3.0, 7.5])
    model = _model()
    idx = {n: i for i, n in enumerate(["P1", "F0", "F1", "F2"])}
    rows = model._raw_edge_rows(win, idx, 4, False)
    (focal, _counter, _dir, _rel, _attr, ts,
     _count) = model._edge_tensors(win, 0, idx, 4, unmasked=True)
    assert focal.numel() == len(rows["focal"])
    assert np.allclose(
        np.asarray(rows["ts"], dtype=np.float32),
        ts.detach().cpu().numpy(),
    )
