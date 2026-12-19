"""`decode_masked` must return exactly what the per-event loop returned.

It used to recompute `stable_mask_group` (a BLAKE2b hash) for every
current-window event on every mask view - B_g times per window - even though
the edge-table builders already memoise that value per event. The rewrite
reads the memoised group and hoists the repeated dict lookups. This test
rebuilds the output with the original algorithm, verbatim, and compares row by
row, including both memo states (cold and warm) so the optimisation cannot
change the result depending on call order.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from src.common.types import Event
from src.data.vocab import Vocab
from src.data.windows import Window
from src.models.event_encoder import EventEncoder
from src.models.masked_graph import MaskedGraphPredictor, stable_mask_group

B_G = 4


def _model() -> MaskedGraphPredictor:
    vocab = Vocab()
    for r in ("EVENT_READ", "EVENT_WRITE", "EVENT_CONNECT"):
        vocab.relation.add(r)
    for t in ("PROCESS", "FILE", "SOCKET"):
        vocab.entity_type.add(t)
    for a in ("", "bash", "python2.7"):
        vocab.attr.add(a)
    vocab.fit_buckets([], [0.5, 2.0], 4, 4)
    vocab.freeze()
    torch.manual_seed(0)
    return MaskedGraphPredictor(
        vocab, EventEncoder(vocab, 16, 4), 16, 16, 16, 2, 4, 4, 0.001
    )


def _events():
    t0 = 1_523_478_987.0
    spec = [
        ("P1", "EVENT_READ", "F1", 0.0, "bash", "PROCESS", "FILE"),
        ("P1", "EVENT_WRITE", "F2", 3.0, "", "PROCESS", "FILE"),
        ("F2", "EVENT_READ", "P2", 4.5, "", "FILE", "PROCESS"),
        ("P2", "EVENT_CONNECT", "N1", 6.0, "python2.7", "PROCESS", "SOCKET"),
        ("P1", "EVENT_READ", "P1", 7.0, "", "PROCESS", "PROCESS"),  # self loop
        ("OUT", "EVENT_READ", "F3", 8.0, "", "PROCESS", "FILE"),     # not eval
    ]
    return [
        Event(src=s, rel=r, dst=d, timestamp=t0 + dt, attr=a,
              src_type=st, dst_type=dtp, host="h", order=i)
        for i, (s, r, d, dt, a, st, dtp) in enumerate(spec)
    ]


def _window(events) -> Window:
    t0 = events[0].timestamp
    return Window(idx=1, t_start=t0 - 1.0, t_end=t0 + 15.0,
                  cur_events=list(events), ctx_events=list(events),
                  eval_nodes={"P1", "P2", "F1", "F2", "N1", "F3"})


def _reference(model, H, idx, etype, win, mask_b):
    """The original implementation, verbatim."""
    dev = H.device
    rows = []
    for e in win.cur_events:
        if stable_mask_group(e, B_G) != mask_b:
            continue
        for focal, role_id, counter, ctr_type in (
            (e.src, 1, e.dst, e.dst_type),
            (e.dst, 2, e.src, e.src_type),
        ):
            if focal not in idx or focal not in win.eval_nodes:
                continue
            attr_id = model.vocab.entity_type.encode(
                etype.get(focal, "<UNK>"))
            age = max(0.0, win.t_end - e.timestamp)
            rows.append((
                focal, e, role_id, counter, ctr_type,
                idx[focal], attr_id, model.vocab.time_bucket(age),
            ))
    if not rows:
        return []
    focal_idx = torch.tensor([r[5] for r in rows], dtype=torch.long, device=dev)
    attr_ids = torch.tensor([r[6] for r in rows], dtype=torch.long, device=dev)
    o = torch.cat([H[focal_idx], model.attr_embed(attr_ids)], dim=-1)
    lp_rel = F.log_softmax(model.head_rel(o), -1)
    lp_role = F.log_softmax(model.head_role(o), -1)
    lp_ctr = F.log_softmax(model.head_ctr(o), -1)
    lp_time = F.log_softmax(model.head_time(o), -1)
    out = []
    for i, row in enumerate(rows):
        focal, event, role_id, counter, ctr_type = row[:5]
        out.append({
            "focal": focal, "event": event,
            "lp_rel": lp_rel[i], "lp_role": lp_role[i],
            "lp_ctr": lp_ctr[i], "lp_time": lp_time[i],
            "y_rel": model.vocab.relation.encode(event.rel),
            "y_role": role_id,
            "y_ctr": model.vocab.entity_type.encode(ctr_type),
            "y_time": row[7],
        })
    return out


def _compare(got, want, memo_state: str) -> None:
    assert len(got) == len(want), f"{memo_state}: row count differs"
    assert len(want) > 0, "test window produced no rows"
    for i, (a, b) in enumerate(zip(got, want)):
        assert a["focal"] == b["focal"], f"{memo_state}: row {i} focal"
        assert a["y_rel"] == b["y_rel"], f"{memo_state}: row {i} y_rel"
        assert a["y_role"] == b["y_role"], f"{memo_state}: row {i} y_role"
        assert a["y_ctr"] == b["y_ctr"], f"{memo_state}: row {i} y_ctr"
        assert a["y_time"] == b["y_time"], f"{memo_state}: row {i} y_time"
        for key in ("lp_rel", "lp_role", "lp_ctr", "lp_time"):
            assert torch.equal(a[key], b[key]), f"{memo_state}: row {i} {key}"


def test_decode_masked_matches_reference_cold_and_warm_memo():
    win = _window(_events())
    nodes, idx, etype = _model()._collect_nodes(win)
    torch.manual_seed(3)
    H = torch.randn(len(nodes), 16)
    for mask_b in range(B_G):
        want = _reference(_model(), H, idx, etype, win, mask_b)
        if not want:
            continue

        cold = _model()                      # empty memo
        _compare(cold.decode_masked(H, idx, etype, win, mask_b, B_G),
                 want, f"cold mask_b={mask_b}")

        warm = _model()
        other = 0 if mask_b != 0 else 1       # populate the memo elsewhere
        warm.decode_masked(H, idx, etype, win, other, B_G)
        _compare(warm.decode_masked(H, idx, etype, win, mask_b, B_G),
                 want, f"warm mask_b={mask_b}")
