"""Context-only nodes have a mask- and window-invariant layer-0 state.

`_seq_summary_for_nodes` skips a node whose masked sequence is empty: it keeps
`seq_state = q_sos` and `z = 0`. A node that has no current-window events is in
that state under *every* mask view, so its layer-0 representation reduces to
`h0_proj([E_type(node), q_sos, 0])` - a pure function of the entity type.

That matters because ~99% of the nodes in a context graph are context-only
(CADETS 4/12: 85 scored entities vs 8,820 context entities per window). It is
an O(1)-validatable reuse target, unlike the shipped policy whose signature
covers the whole incident neighbourhood.
"""
from __future__ import annotations

import torch

from src.common.types import Event
from src.data.vocab import Vocab
from src.data.windows import Window, node_incident_sequences
from src.models.causal_seq import CausalSeqPredictor
from src.models.event_encoder import EventEncoder
from src.models.masked_graph import MaskedGraphPredictor, stable_mask_group


def _model():
    vocab = Vocab()
    vocab.relation.add("READ")
    vocab.entity_type.add("PROCESS")
    vocab.entity_type.add("FILE")
    vocab.attr.add("")
    vocab.fit_buckets([], [1.0], 2, 2)
    vocab.freeze()
    encoder = EventEncoder(vocab, 16, 2)
    seq = CausalSeqPredictor(vocab, encoder, 16, 2)
    graph = MaskedGraphPredictor(vocab, encoder, 16, 16, 16, 2, 4, 2, 0.001)
    return graph, seq


def _window(t0: float, context_dsts: list[str], ctx_ts: float | None = None) -> Window:
    """Current event P1->F1 plus context-only edges into `context_dsts`."""
    cur = [Event(src="P1", rel="READ", dst="F1", timestamp=t0 + 1.0, attr="",
                 src_type="PROCESS", dst_type="FILE", host="h", order=1)]
    ctx = list(cur)
    for i, dst in enumerate(context_dsts):
        ctx.insert(0, Event(
            src="P9", rel="READ", dst=dst,
            timestamp=(ctx_ts if ctx_ts is not None else t0) - 0.5,
            attr="", src_type="PROCESS", dst_type="FILE", host="h", order=i))
    return Window(idx=0, t_start=t0, t_end=t0 + 15.0, cur_events=cur,
                  ctx_events=ctx, eval_nodes={"P1", "F1"})


def _h0_for(graph, seq_model, win: Window, mask_b: int) -> tuple:
    nodes, idx, etype = graph._collect_nodes(win)
    seqs = node_incident_sequences(win)
    targets = {e.src for e in win.cur_events
               if stable_mask_group(e, 4) == mask_b}
    targets |= {e.dst for e in win.cur_events
                if stable_mask_group(e, 4) == mask_b}
    H0, _idx, out_nodes, _ = graph.encode_layer0(
        win, mask_b, seqs, seq_model, 1.0, targets, 4,
        nodes=nodes, idx=idx, etype=etype,
    )
    return H0, out_nodes


def test_context_only_node_h0_is_mask_and_window_invariant():
    graph, seq_model = _model()
    # FOLD appears only in the context events of window 0 (and a later one),
    # never in cur_events, so it is context-only under every mask view.
    w0 = _window(1_523_435_282.0, ["FOLD"])
    w1 = _window(1_523_435_297.0, ["FOLD"])

    states = []
    for win in (w0, w1):
        for mask_b in range(4):
            H0, out_nodes = _h0_for(graph, seq_model, win, mask_b)
            assert "FOLD" in out_nodes
            states.append(H0[out_nodes.index("FOLD")])
    ref = states[0]
    for s in states[1:]:
        assert torch.allclose(ref, s, atol=1e-6), (
            "context-only node layer-0 state changed across mask views or windows"
        )


def test_context_only_h0_depends_only_on_entity_type():
    graph, seq_model = _model()
    w = _window(1_523_435_282.0, ["FOLD", "FOLD2"])
    H0, out_nodes = _h0_for(graph, seq_model, w, 0)
    # FOLD and FOLD2 are both FILE, both context-only: same row.
    a = H0[out_nodes.index("FOLD")]
    b = H0[out_nodes.index("FOLD2")]
    assert torch.allclose(a, b, atol=1e-6)
