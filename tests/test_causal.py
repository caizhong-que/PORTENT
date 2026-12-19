from __future__ import annotations

import torch

from src.common.types import Event
from src.data.vocab import Vocab
from src.models.causal_seq import CausalSeqPredictor
from src.models.event_encoder import EventEncoder


def _make_model():
    vocab = Vocab()
    for token in ["OPEN", "CLOSE", "READ"]:
        vocab.relation.add(token)
    for token in ["PROCESS", "FILE", "SOCKET"]:
        vocab.entity_type.add(token)
    vocab.attr.add("")
    vocab.fit_buckets([], [], 2, 2)
    vocab.freeze()
    encoder = EventEncoder(vocab, 16, 2)
    return vocab, CausalSeqPredictor(vocab, encoder, 16, 2)


def test_future_event_does_not_change_own_prediction():
    vocab, model = _make_model()
    model.eval()
    base = [
        Event(src="P", rel="OPEN", dst="F", timestamp=1.0, attr="",
              src_type="PROCESS", dst_type="FILE", host="h", order=1),
        Event(src="P", rel="READ", dst="F", timestamp=2.0, attr="",
              src_type="PROCESS", dst_type="FILE", host="h", order=2),
    ]
    modified = base + [
        Event(src="P", rel="CLOSE", dst="F", timestamp=3.0, attr="",
              src_type="PROCESS", dst_type="FILE", host="h", order=3),
    ]
    first = model.forward_node(base, "P", 1.0)
    second = model.forward_node(modified, "P", 1.0)
    assert torch.allclose(
        first["logp_rel"][0], second["logp_rel"][0], atol=1e-6
    )
    assert torch.allclose(
        first["logp_ctr"][0], second["logp_ctr"][0], atol=1e-6
    )
