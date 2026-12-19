from __future__ import annotations

import torch

from src.common.types import Event
from src.data.vocab import Vocab
from src.data.windows import Window
from src.models.causal_seq import CausalSeqPredictor
from src.models.event_encoder import EventEncoder
from src.models.masked_graph import MaskedGraphPredictor, stable_mask_group


def _model(agg: str) -> MaskedGraphPredictor:
    vocab = Vocab()
    for token in ["OPEN", "READ", "WRITE"]:
        vocab.relation.add(token)
    for token in ["PROCESS", "FILE"]:
        vocab.entity_type.add(token)
    vocab.attr.add("")
    vocab.fit_buckets([], [1.0], 2, 2)
    vocab.freeze()
    encoder = EventEncoder(vocab, 16, 2)
    return MaskedGraphPredictor(
        vocab, encoder, 16, 16, 16, 2, 4, 2, 0.001, 0.0, agg
    )


def test_aggregate_modes_pick_the_expected_message():
    """`last` must return the newest edge, `max` the elementwise maximum."""
    m = _model("last")
    # Three edges onto focal 0; edge 2 is the most recent (smallest age).
    messages = torch.tensor([[1.0, 1.0], [2.0, 0.0], [3.0, -5.0]])
    focal = torch.zeros(3, dtype=torch.long)
    age = torch.tensor([10.0, 20.0, 0.5])

    assert torch.equal(
        m._aggregate(messages, focal, age, 1),
        torch.tensor([[3.0, -5.0]]),
    )

    m_max = _model("max")
    assert torch.equal(
        m_max._aggregate(messages, focal, age, 1),
        torch.tensor([[3.0, 1.0]]),
    )


def test_mean_mode_is_unchanged():
    """Default aggregation stays the plain mean over incident messages."""
    m = _model("mean")
    messages = torch.tensor([[1.0, 1.0], [3.0, 5.0]])
    focal = torch.tensor([0, 0])
    age = torch.tensor([1.0, 2.0])
    assert torch.equal(
        m._aggregate(messages, focal, age, 1),
        torch.tensor([[2.0, 3.0]]),
    )


def test_forward_runs_for_every_aggregation():
    events = [
        Event(src="P1", rel="OPEN", dst="F1", timestamp=1.0, attr="",
              src_type="PROCESS", dst_type="FILE", host="h", order=1),
        Event(src="P1", rel="READ", dst="F1", timestamp=2.0, attr="",
              src_type="PROCESS", dst_type="FILE", host="h", order=2),
        Event(src="P1", rel="WRITE", dst="F2", timestamp=30.0, attr="",
              src_type="PROCESS", dst_type="FILE", host="h", order=3),
    ]
    win = Window(
        idx=0, t_start=0.0, t_end=60.0,
        cur_events=events, ctx_events=events, eval_nodes={"P1", "F1", "F2"},
    )
    seqs = {v: events for v in ("P1", "F1", "F2")}
    outs = {}
    for agg in ("mean", "max", "last"):
        torch.manual_seed(0)
        model = _model(agg)
        seq_model = CausalSeqPredictor(model.vocab, model.encoder, 16, 2)
        for mask_b in range(4):
            targets = set()
            for e in events:
                if stable_mask_group(e, 4) == mask_b:
                    targets |= {e.src, e.dst}
            H, idx, etype = model(win, mask_b, seqs, seq_model, 1.0, targets, 4)
            assert H.shape == (len(idx), 16)
            assert torch.isfinite(H).all(), f"{agg} produced non-finite rows"
            outs.setdefault(agg, {})[mask_b] = H
    # The pooled variants must actually change the layer output.
    assert not torch.equal(outs["mean"][2], outs["last"][2])
