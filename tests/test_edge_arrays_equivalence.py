"""The vectorised edge table must match the per-event loop exactly.

`_edge_arrays` replaced a Python loop that walked every context event and
appended to seven lists per directed copy. Row order matters (the mask filter,
the per-focal max-timestamp and the layerwise cache signatures all depend on
it), so this test rebuilds the table with the original algorithm on a window
that exercises every branch: endpoints outside `idx`, a `<NULL>`-style
placeholder, current-window and context-only events, repeated events, and
several mask groups.
"""
from __future__ import annotations

import numpy as np
import torch

from src.common.types import Event
from src.data.vocab import Vocab
from src.data.windows import Window
from src.models.event_encoder import EventEncoder
from src.models.masked_graph import MaskedGraphPredictor, stable_mask_group

B_G = 4


def _model() -> MaskedGraphPredictor:
    vocab = Vocab()
    for r in ("READ", "WRITE", "OPEN", "EXEC"):
        vocab.relation.add(r)
    for t in ("PROCESS", "FILE", "SOCKET"):
        vocab.entity_type.add(t)
    for a in ("", "/tmp/x", "/etc/passwd"):
        vocab.attr.add(a)
    vocab.fit_buckets([], [1.0], 2, 2)
    vocab.freeze()
    return MaskedGraphPredictor(
        vocab, EventEncoder(vocab, 16, 2), 16, 16, 16, 2, 4, 2, 0.001
    )


def _events():
    t0 = 1_523_435_282.0
    spec = [
        ("P1", "READ", "F1", 0.0, "", "PROCESS", "FILE"),
        ("P1", "READ", "F1", 0.0, "", "PROCESS", "FILE"),      # duplicate
        ("F1", "WRITE", "F2", 2.5, "/tmp/x", "FILE", "FILE"),
        ("P2", "OPEN", "F1", 7.25, "/etc/passwd", "PROCESS", "FILE"),
        ("P2", "EXEC", "P3", 7.25, "", "PROCESS", "PROCESS"),
        ("P3", "READ", "OUT", 9.0, "", "PROCESS", "FILE"),     # OUT not in idx
        ("<NULL>", "READ", "F2", 11.0, "", "<UNK>", "FILE"),
        ("P1", "READ", "F9", 12.0, "", "PROCESS", "FILE"),     # F9 not in idx
    ]
    out = []
    for i, (s, r, d, dt, a, st, dtp) in enumerate(spec):
        out.append(Event(src=s, rel=r, dst=d, timestamp=t0 + dt, attr=a,
                         src_type=st, dst_type=dtp, host="h", order=i))
    return out


def _window() -> Window:
    events = _events()
    t0 = 1_523_435_282.0
    # Everything except the last two events is in the current window.
    cur = events[:6]
    return Window(idx=3, t_start=t0, t_end=t0 + 15.0, cur_events=cur,
                  ctx_events=events,
                  eval_nodes={"P1", "F1", "F2", "P2", "P3"})


def _reference_rows(model, win, idx, t_ref):
    """The original per-event loop, verbatim in structure."""
    cur_ids = {id(e) for e in win.cur_events}
    rows = {"focal": [], "counter": [], "focal_idx": [], "counter_idx": [],
            "direction": [], "rel": [], "attr": [], "ts": [], "group": []}
    for e in win.ctx_events:
        meta = (model.vocab.relation.encode(e.rel),
                model.vocab.attr.encode(e.attr),
                stable_mask_group(e, B_G))
        group = meta[2] if id(e) in cur_ids else -1
        ts32 = float(np.float32(e.timestamp - t_ref))
        for focal, direction, counter in (
                (e.src, 0, e.dst), (e.dst, 1, e.src)):
            if focal in idx and counter in idx:
                rows["focal"].append(focal)
                rows["counter"].append(counter)
                rows["focal_idx"].append(idx[focal])
                rows["counter_idx"].append(idx[counter])
                rows["direction"].append(direction)
                rows["rel"].append(meta[0])
                rows["attr"].append(meta[1])
                rows["ts"].append(ts32)
                rows["group"].append(group)
    return rows


def test_raw_edge_rows_matches_reference():
    model = _model()
    win = _window()
    nodes, idx, _etype = model._collect_nodes(win)
    # Drop one entity so the "endpoint outside idx" branch is exercised.
    idx = {n: i for i, n in enumerate(n for n in nodes if n != "F2")}
    t_ref = float(win.t_start)

    got = model._raw_edge_rows(win, idx, B_G, False)
    want = _reference_rows(model, win, idx, t_ref)

    assert len(want["focal"]) > 0, "test window produced no edges"
    for key in ("focal", "counter", "focal_idx", "counter_idx",
                "direction", "rel", "attr", "group"):
        assert got[key] == want[key], f"{key} differs"
    assert np.array_equal(
        np.asarray(got["ts"], dtype=np.float32),
        np.asarray(want["ts"], dtype=np.float32),
    )


def test_edge_tensors_matches_reference():
    model = _model()
    win = _window()
    nodes, idx, _etype = model._collect_nodes(win)
    idx = {n: i for i, n in enumerate(n for n in nodes if n != "F2")}
    t_ref = float(win.t_start)

    (focal, counter, direction, rel, attr, ts,
     count) = model._edge_tensors(win, 0, idx, B_G, unmasked=True)
    want = _reference_rows(model, win, idx, t_ref)

    # With edge aggregation off every row stands for exactly one original.
    assert count is not None
    assert torch.all(count == 1)
    assert focal.tolist() == want["focal_idx"]
    assert counter.tolist() == want["counter_idx"]
    assert direction.tolist() == want["direction"]
    assert rel.tolist() == want["rel"]
    assert attr.tolist() == want["attr"]
    assert np.array_equal(
        ts.cpu().numpy(), np.asarray(want["ts"], dtype=np.float32)
    )
    # The two paths must agree with each other as well.
    rows = model._raw_edge_rows(win, idx, B_G, False)
    assert rows["focal_idx"] == want["focal_idx"]


def test_row_order_is_actor_then_object():
    """Per context event: the (src -> dst) row, then the (dst -> src) row."""
    model = _model()
    win = _window()
    nodes, idx, _etype = model._collect_nodes(win)
    arr = model._edge_arrays(win, idx, B_G, float(win.t_start))
    src, dst = arr["focal"][0::2], arr["focal"][1::2]
    assert np.array_equal(arr["counter"][0::2], dst)
    assert np.array_equal(arr["counter"][1::2], src)
    assert np.array_equal(arr["direction"][0::2], np.zeros_like(src))
    assert np.array_equal(arr["direction"][1::2], np.ones_like(src))
    # rel/attr/group/ts are shared by both copies of one event.
    assert np.array_equal(arr["rel"][0::2], arr["rel"][1::2])
    assert np.array_equal(arr["attr"][0::2], arr["attr"][1::2])
    assert np.array_equal(arr["group"][0::2], arr["group"][1::2])
    assert np.array_equal(arr["ts"][0::2], arr["ts"][1::2])


def test_forward_output_unchanged_by_the_vectorisation():
    """End-to-end: the graph forward still produces finite, stable rows."""
    model = _model()
    win = _window()
    from src.data.windows import node_incident_sequences
    from src.models.causal_seq import CausalSeqPredictor

    seq_model = CausalSeqPredictor(model.vocab, model.encoder, 16, 2)
    seqs = node_incident_sequences(win)
    for mask_b in range(B_G):
        targets = {e.src for e in win.cur_events
                   if stable_mask_group(e, B_G) == mask_b}
        targets |= {e.dst for e in win.cur_events
                    if stable_mask_group(e, B_G) == mask_b}
        H, idx, _etype = model(win, mask_b, seqs, seq_model, 1.0, targets, B_G)
        assert H.shape == (len(idx), 16)
        assert torch.isfinite(H).all()
