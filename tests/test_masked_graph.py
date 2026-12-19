from __future__ import annotations

import torch

from src.common.types import Event
from src.data.vocab import Vocab
from src.data.windows import Window
from src.models.causal_seq import CausalSeqPredictor
from src.models.event_encoder import EventEncoder
from src.models.masked_graph import MaskedGraphPredictor, stable_mask_group


def _make_models():
    vocab = Vocab()
    for token in ["OPEN", "READ"]:
        vocab.relation.add(token)
    for token in ["PROCESS", "FILE"]:
        vocab.entity_type.add(token)
    vocab.attr.add("")
    vocab.fit_buckets([], [1.0], 2, 2)
    vocab.freeze()
    encoder = EventEncoder(vocab, 16, 2)
    seq_model = CausalSeqPredictor(vocab, encoder, 16, 2)
    graph_model = MaskedGraphPredictor(
        vocab, encoder, 16, 16, 16, 2, 4, 2, 0.001
    )
    return vocab, seq_model, graph_model


def test_stable_mask_group_deterministic():
    ev = Event(src="A", rel="R", dst="B", timestamp=1.0, attr="",
               src_type="P", dst_type="F", host="h", order=1)
    assert stable_mask_group(ev, 4) == stable_mask_group(ev, 4)


def test_masked_graph_forward_and_decode():
    vocab, seq_model, graph_model = _make_models()
    events = [
        Event(src="P1", rel="OPEN", dst="F1", timestamp=1.0, attr="",
              src_type="PROCESS", dst_type="FILE", host="h", order=1),
        Event(src="P1", rel="READ", dst="F1", timestamp=2.0, attr="",
              src_type="PROCESS", dst_type="FILE", host="h", order=2),
    ]
    win = Window(
        idx=0, t_start=0.0, t_end=60.0,
        cur_events=events, ctx_events=events, eval_nodes={"P1", "F1"},
    )
    seqs = {"P1": events, "F1": events}
    for mask_b in range(4):
        targets = {e.src for e in events if stable_mask_group(e, 4) == mask_b}
        targets |= {e.dst for e in events if stable_mask_group(e, 4) == mask_b}
        H, idx, etype = graph_model(win, mask_b, seqs, seq_model, 1.0,
                                    targets, 4)
        dec = graph_model.decode_masked(H, idx, etype, win, mask_b, 4)
        assert isinstance(H, torch.Tensor)
        assert all("lp_rel" in d for d in dec)
