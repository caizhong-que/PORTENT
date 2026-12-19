"""The incremental edge table must be bit-identical to the full rebuild.

`_edge_arrays_incremental` carries the previous window's per-event columns
forward and only resolves the events that newly entered the context. It is
only allowed to do that when the overlap is provably the suffix of the
previous context, so this drives real `Windowizer` output - a tightened
context cap included, which is what makes the truncation branch fire - and
compares every column against a full rebuild on the same window.
"""
from __future__ import annotations

import numpy as np
import pytest

from src.common.types import Event
from src.data.vocab import Vocab
from src.data.windows import Windowizer
from src.models.event_encoder import EventEncoder
from src.models.masked_graph import MaskedGraphPredictor

B_G = 4
COLUMNS = ("focal", "counter", "direction", "rel", "attr", "group", "ts")


def _model(incremental: bool) -> MaskedGraphPredictor:
    vocab = Vocab()
    for r in ("READ", "WRITE", "OPEN", "EXEC", "CONNECT"):
        vocab.relation.add(r)
    for t in ("PROCESS", "FILE", "SOCKET"):
        vocab.entity_type.add(t)
    for a in ("", "/tmp/x", "/etc/passwd"):
        vocab.attr.add(a)
    vocab.fit_buckets([], [1.0], 2, 2)
    vocab.freeze()
    return MaskedGraphPredictor(
        vocab, EventEncoder(vocab, 16, 2), 16, 16, 16, 2, 4, 2, 0.001,
        edge_incremental=incremental,
    )


def _stream(n_windows: int = 24, per_window: int = 30):
    """A stream with new entities every window, plus repeat visitors."""
    t0 = 1_523_435_282.0
    evs = []
    order = 0
    for w in range(n_windows):
        for k in range(per_window):
            ts = t0 + w * 15.0 + k * (15.0 / per_window)
            # A stable core keeps the context overlap non-trivial; a new id per
            # window forces the node index to change every step.
            actor = f"P{w % 3}" if k % 3 else f"N{w}"
            target = f"F{k % 7}"
            evs.append(Event(
                src=actor, rel=("READ", "WRITE", "OPEN", "EXEC")[k % 4],
                dst=target, timestamp=ts, attr="" if k % 5 else "/tmp/x",
                src_type="PROCESS", dst_type="FILE", host="h",
                obj_path="" if k % 5 else "/tmp/x", order=order))
            order += 1
    return evs


def _arrays(model, win, idx, t_ref) -> dict:
    return model._edge_arrays(win, idx, B_G, t_ref)


@pytest.mark.parametrize("cap", [0, 50])
def test_incremental_matches_full(cap: int) -> None:
    full = _model(False)
    inc = _model(True)
    wz = Windowizer(L_w=15.0, L_g=60.0, max_context_events=cap)
    seen = 0
    for win in wz.process(iter(_stream())):
        nodes, idx, _ = full._collect_nodes(win)
        t_ref = float(win.t_start)
        a = _arrays(full, win, idx, t_ref)
        b = _arrays(inc, win, idx, t_ref)
        for col in COLUMNS:
            assert np.array_equal(a[col], b[col]), (
                f"window {win.idx} column {col} differs "
                f"({a[col].shape} vs {b[col].shape})")
        seen += 1
    assert seen > 5
    # The overlap should be discovered on essentially every window; a run of
    # silent fallbacks would make the switch pointless even though it is
    # correct.
    assert inc.inc_reused >= seen - 2, (
        f"only {inc.inc_reused}/{seen} windows reused the previous table")


def test_repeated_calls_on_one_window_are_stable() -> None:
    """Calling twice for the same window must not corrupt the carried state."""
    full, inc = _model(False), _model(True)
    wz = Windowizer(L_w=15.0, L_g=60.0, max_context_events=0)
    wins = list(wz.process(iter(_stream(n_windows=8))))
    win = wins[-1]
    nodes, idx, _ = full._collect_nodes(win)
    t_ref = float(win.t_start)
    a1 = _arrays(full, win, idx, t_ref)
    b1 = _arrays(inc, win, idx, t_ref)
    b2 = _arrays(inc, win, idx, t_ref)
    for col in COLUMNS:
        assert np.array_equal(a1[col], b1[col])
        assert np.array_equal(b1[col], b2[col])


def test_falls_back_when_history_is_missing() -> None:
    """A fresh model with no carried state must still produce the right table."""
    full, inc = _model(False), _model(True)
    wz = Windowizer(L_w=15.0, L_g=60.0, max_context_events=0)
    wins = list(wz.process(iter(_stream(n_windows=4))))
    win = wins[1]
    nodes, idx, _ = full._collect_nodes(win)
    a = _arrays(full, win, idx, float(win.t_start))
    b = _arrays(inc, win, idx, float(win.t_start))
    for col in COLUMNS:
        assert np.array_equal(a[col], b[col])
    assert inc.inc_rebuilt == 1
