"""The causal (cross-window) sequence builder.

`node_incident_sequences_recent` feeds the sequence branch the node's most
recent `k` incident events inside the context horizon, in stream order, while
the graph branch keeps the current-window views. These tests pin the ordering,
the `k` cap, and the evaluated-node restriction.
"""
from __future__ import annotations

from src.common.types import Event
from src.data.windows import (Window, node_incident_sequences,
                              node_incident_sequences_recent)


def _ev(src, dst, ts, order):
    return Event(src=src, rel="EVENT_READ", dst=dst, timestamp=ts, attr="",
                 src_type="PROCESS", dst_type="FILE", host="h", order=order)


def _window():
    # ctx_events spans several windows; cur_events is the last one.
    ctx = [
        _ev("P1", "F1", 10.0, 0),
        _ev("P1", "F2", 20.0, 1),
        _ev("P2", "F1", 30.0, 2),
        _ev("P1", "F3", 40.0, 3),
        _ev("P1", "F4", 50.0, 4),
    ]
    cur = ctx[-2:]
    return Window(idx=1, t_start=45.0, t_end=60.0, cur_events=cur,
                  ctx_events=ctx, eval_nodes={"P1", "F1"})


def test_window_variant_keeps_current_window_only():
    win = _window()
    seqs = node_incident_sequences(win)
    assert len(seqs["P1"]) == 2          # only the 40 s and 50 s events
    assert len(seqs["F1"]) == 0 or "F1" not in seqs


def test_recent_k_walks_the_context_horizon_in_order():
    win = _window()
    seqs = node_incident_sequences_recent(win, 64)
    p1 = seqs["P1"]
    assert [e.timestamp for e in p1] == [10.0, 20.0, 40.0, 50.0]
    # eval_nodes only: P2 is not evaluated, so it never appears as a key
    assert "P2" not in seqs
    # both endpoints are collected, like the current-window version
    assert [e.timestamp for e in seqs["F1"]] == [10.0, 30.0]


def test_recent_k_caps_to_the_newest_events():
    win = _window()
    seqs = node_incident_sequences_recent(win, 2)
    assert [e.timestamp for e in seqs["P1"]] == [40.0, 50.0]


def test_k_zero_means_no_cap():
    win = _window()
    seqs = node_incident_sequences_recent(win, 0)
    assert len(seqs["P1"]) == 4
