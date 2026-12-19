"""Rarity-ranked context selection must keep the events the score depends on.

Two invariants matter more than the ranking itself: the budget is respected,
and every event of the window just closed survives - those are the masked
targets, so dropping one silently removes a prediction.
"""
from __future__ import annotations

import numpy as np

from src.common.types import Event
from src.data.vocab import Vocab
from src.data.windows import Window

from tests.test_edge_arrays_equivalence import B_G, _model


def _event(i: int, rel: str, dst_type: str, ts: float) -> Event:
    return Event(src=f"P{i % 5}", rel=rel, dst=f"F{i % 9}", timestamp=ts,
                 attr="", src_type="PROCESS", dst_type=dst_type, host="h",
                 obj_path="", order=i)


def _window(n_ctx: int = 400, n_cur: int = 40):
    ts = 1_500_000_000.0
    ctx = []
    for i in range(n_ctx - n_cur):
        # most events are routine READs, a few are unusual
        rel, dst_type = (("READ", "FILE") if i % 20 else ("EXEC", "MODULE"))
        ctx.append(_event(i, rel, dst_type, ts + i * 0.1))
    cur = [_event(10_000 + i, "READ", "FILE", ts + 100.0 + i * 0.01)
           for i in range(n_cur)]
    return Window(idx=0, t_start=ts, t_end=ts + 15.0, cur_events=cur,
                  ctx_events=ctx + cur)


def _trained_model(budget: int):
    model = _model()
    vocab = model.vocab
    vocab.build_from_events(_window().ctx_events)
    vocab.finalize_freqs()
    model.context_rarity_budget = budget
    return model


def test_budget_is_respected_and_tail_survives():
    win = _window()
    model = _trained_model(budget=120)
    sel = model._rarity_context(win)
    assert len(sel) <= 120
    kept = {id(e) for e in sel}
    missing = [e for e in win.cur_events if id(e) not in kept]
    assert not missing, f"dropped {len(missing)} current-window events"
    ts = [e.timestamp for e in sel]
    assert ts == sorted(ts)


def test_rare_events_are_preferred_over_routine_ones():
    win = _window()
    model = _trained_model(budget=120)
    sel = set(id(e) for e in model._rarity_context(win))
    rare = [e for e in win.ctx_events if e.rel == "EXEC"]
    assert rare, "fixture should contain some rare events"
    kept_rare = sum(1 for e in rare if id(e) in sel)
    # rare events are 5% of the context and the budget is 30% of it, so all of
    # them should fit
    assert kept_rare == len(rare)


def test_disabled_budget_returns_the_original_context():
    win = _window()
    model = _trained_model(budget=0)
    assert model._rarity_context(win) is win.ctx_events


def test_missing_frequency_table_falls_back():
    """An empty vocab must not silently empty the graph."""
    win = _window()
    model = _model()
    model.vocab.pair_freq.clear()
    model.context_rarity_budget = 120
    assert model._rarity_context(win) is win.ctx_events


def test_graph_builds_on_the_selected_context():
    win = _window()
    plain = _trained_model(budget=0)
    trimmed = _trained_model(budget=120)
    nodes, idx, _ = plain._collect_nodes(win)
    a = plain._edge_arrays(win, idx, B_G, float(win.t_start))
    b = trimmed._edge_arrays(win, idx, B_G, float(win.t_start))
    assert 0 < b["focal"].size < a["focal"].size
    assert b["focal"].size == 2 * (len(trimmed._rarity_context(win)))
