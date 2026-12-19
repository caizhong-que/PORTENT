from __future__ import annotations

import math
from collections import defaultdict

import torch

from src.cache.store import LayerwiseCache
from src.common.types import Event
from src.data.vocab import Vocab
from src.data.windows import Window
from src.models.causal_seq import CausalSeqPredictor
from src.models.event_encoder import EventEncoder
from src.models.masked_graph import MaskedGraphPredictor, stable_mask_group


def _make_models():
    vocab = Vocab()
    for token in ["OPEN", "READ", "CLOSE"]:
        vocab.relation.add(token)
    for token in ["PROCESS", "FILE", "SOCKET"]:
        vocab.entity_type.add(token)
    vocab.attr.add("")
    vocab.fit_buckets([], [1.0], 3, 3)
    vocab.freeze()
    encoder = EventEncoder(vocab, 16, 3)
    seq_model = CausalSeqPredictor(vocab, encoder, 16, 3)
    graph_model = MaskedGraphPredictor(
        vocab, encoder, 16, 16, 16, 2, 4, 3, 0.001
    )
    seq_model.eval()
    graph_model.eval()
    return vocab, seq_model, graph_model


def test_batch_seq_loss_equals_individual_losses():
    vocab, model, _ = _make_models()
    seq_a = [
        Event(src="A", rel="OPEN", dst="F", timestamp=1.0, attr="",
              src_type="PROCESS", dst_type="FILE", host="h", order=1),
        Event(src="A", rel="READ", dst="F", timestamp=2.0, attr="",
              src_type="PROCESS", dst_type="FILE", host="h", order=2),
    ]
    seq_b = [
        Event(src="B", rel="CLOSE", dst="F", timestamp=3.0, attr="",
              src_type="PROCESS", dst_type="FILE", host="h", order=1),
    ]
    batch = [(seq_a, "A"), (seq_b, "B")]
    batch_loss = model.loss(
        batch, tau0=1.0, lam_rel=1.0, lam_ctr=1.0,
        lam_time=0.2, kappa=1.0,
    )
    total_cat = 0.0
    total_time = 0.0
    n_cat = 0
    n_time = 0
    for seq, focal in batch:
        o = model.forward_node(seq, focal, 1.0)
        n = o["n"]
        total_cat += (
            torch.nn.functional.nll_loss(
                o["logp_rel"], o["rel_t"], reduction="sum"
            )
            + torch.nn.functional.nll_loss(
                o["logp_ctr"], o["ctr_t"], reduction="sum"
            )
        )
        n_cat += n
        if n > 1:
            total_time += torch.nn.functional.huber_loss(
                o["delta_hat"][1:], o["delta_t"][1:],
                delta=1.0, reduction="sum",
            )
            n_time += n - 1
    total = total_cat / n_cat + 0.2 * total_time / n_time
    reference = total if isinstance(total, torch.Tensor) else torch.tensor(total)
    assert torch.allclose(batch_loss, reference, atol=1e-5)


def test_vectorized_graph_matches_reference():
    vocab, seq_model, graph_model = _make_models()
    events = [
        Event(src="P1", rel="OPEN", dst="F1", timestamp=1.0, attr="",
              src_type="PROCESS", dst_type="FILE", host="h", order=1),
        Event(src="P1", rel="READ", dst="F1", timestamp=2.0, attr="",
              src_type="PROCESS", dst_type="FILE", host="h", order=2),
        Event(src="F1", rel="CLOSE", dst="P1", timestamp=3.0, attr="",
              src_type="FILE", dst_type="PROCESS", host="h", order=3),
    ]
    win = Window(
        idx=0, t_start=0.0, t_end=60.0,
        cur_events=events, ctx_events=events, eval_nodes={"P1", "F1"},
    )
    seqs = {"P1": events, "F1": events}
    mask_b = 0
    targets = {e.src for e in events if stable_mask_group(e, 4) == mask_b}
    targets |= {e.dst for e in events if stable_mask_group(e, 4) == mask_b}
    H, idx, etype = graph_model(
        win, mask_b, seqs, seq_model, 1.0, targets, 4
    )

    H0, _, _, _ = graph_model.encode_layer0(
        win, mask_b, seqs, seq_model, 1.0, targets, 4
    )
    inc = defaultdict(list)
    cur_ids = {id(e) for e in win.cur_events}
    for e in win.ctx_events:
        if id(e) in cur_ids and stable_mask_group(e, 4) == mask_b:
            continue
        for focal, direction, counter in (
            (e.src, "out", e.dst), (e.dst, "in", e.src)):
            if focal in idx and counter in idx:
                inc[focal].append((e, direction, counter))
    node_max_ts = {
        v: max(ev.timestamp for ev, _, _ in edges)
        for v, edges in inc.items()
    }
    dev = H.device
    ref = H0
    for ell in range(graph_model.layers):
        H_new = graph_model.W_s[ell](ref)
        agg = torch.zeros_like(ref)
        for v, edges in inc.items():
            vi = idx[v]
            msgs = []
            tmax = node_max_ts[v]
            for ev, direction, counter in edges:
                age = max(0.0, tmax - ev.timestamp)
                omega = math.exp(-graph_model.gamma * age)
                r_emb = graph_model.encoder.E_r(
                    torch.tensor(
                        graph_model.vocab.relation.encode(ev.rel), device=dev))
                a_emb = graph_model.encoder.E_a(
                    torch.tensor(
                        graph_model.vocab.attr.encode(ev.attr), device=dev))
                age_emb = graph_model.E_age(
                    graph_model._age_bucket_tensor(
                        torch.tensor(age, device=dev)
                    )
                )
                m_in = torch.cat(
                    [ref[idx[counter]], r_emb, a_emb, age_emb], dim=-1)
                phi = (
                    graph_model.phi_in[ell] if direction == "in"
                    else graph_model.phi_out[ell]
                )
                msgs.append(omega * phi(m_in))
            if msgs:
                agg[vi] = torch.stack(msgs, 0).mean(0)
        ref = torch.relu(
            H_new + graph_model.W_m[ell](graph_model.drop(agg))
        )
    assert torch.allclose(H, ref, atol=1e-5)


def test_cache_forward_preserves_outputs():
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
    mask_b = 0
    targets = {e.src for e in events if stable_mask_group(e, 4) == mask_b}
    targets |= {e.dst for e in events if stable_mask_group(e, 4) == mask_b}

    fresh, _, _ = graph_model(win, mask_b, seqs, seq_model, 1.0,
                              targets, 4)
    cache = LayerwiseCache(graph_model.layers)
    first, _, _ = graph_model(win, mask_b, seqs, seq_model, 1.0,
                              targets, 4, cache=cache,
                              cfg_id="test", window_idx=0)
    second, _, _ = graph_model(win, mask_b, seqs, seq_model, 1.0,
                               targets, 4, cache=cache,
                               cfg_id="test", window_idx=1)
    assert torch.allclose(first, fresh, atol=1e-5)
    assert torch.allclose(second, fresh, atol=1e-5)
    assert cache.stats["L0_hit"] > 0


def test_chunked_batch_matches_unlimited():
    vocab, model, _ = _make_models()
    seqs = {
        "A": [
            Event(src="A", rel="OPEN", dst="F", timestamp=1.0, attr="",
                  src_type="PROCESS", dst_type="FILE", host="h", order=1),
            Event(src="A", rel="READ", dst="F", timestamp=2.0, attr="",
                  src_type="PROCESS", dst_type="FILE", host="h", order=2),
            Event(src="A", rel="CLOSE", dst="F", timestamp=3.0, attr="",
                  src_type="PROCESS", dst_type="FILE", host="h", order=3),
        ],
        "B": [
            Event(src="B", rel="OPEN", dst="F", timestamp=4.0, attr="",
                  src_type="PROCESS", dst_type="FILE", host="h", order=1),
            Event(src="B", rel="READ", dst="F", timestamp=5.0, attr="",
                  src_type="PROCESS", dst_type="FILE", host="h", order=2),
        ],
        "C": [
            Event(src="C", rel="CLOSE", dst="F", timestamp=6.0, attr="",
                  src_type="PROCESS", dst_type="FILE", host="h", order=1),
        ],
    }
    unlimited = model.forward_batch(seqs, 1.0)
    chunked = model.forward_batch(seqs, 1.0, max_batch_events=5)
    assert unlimited["node_ids"] == chunked["node_ids"]
    valid = chunked["valid"]
    assert torch.allclose(
        unlimited["logp_rel"][valid], chunked["logp_rel"][valid], atol=1e-5
    )
    assert torch.allclose(
        unlimited["logp_ctr"][valid], chunked["logp_ctr"][valid], atol=1e-5
    )
    assert torch.allclose(
        unlimited["delta_hat"][valid], chunked["delta_hat"][valid], atol=1e-5
    )
    assert torch.allclose(
        unlimited["final_states"], chunked["final_states"], atol=1e-5
    )


def test_sequence_limit_chunks_long_nodes_without_truncation():
    vocab, model, _ = _make_models()
    seq = [
        Event(src="A", rel="OPEN", dst="F", timestamp=float(i), attr="",
              src_type="PROCESS", dst_type="FILE", host="h", order=i)
        for i in range(1, 6)
    ]
    chunked = model.forward_batch({"A": seq}, 1.0, sequence_limit=2)
    full = model.forward_batch({"A": seq}, 1.0)
    assert int(chunked["lengths"][0]) == 5
    valid = chunked["valid"]
    assert torch.allclose(
        chunked["logp_rel"][valid], full["logp_rel"][valid], atol=1e-5
    )
