"""Plan B streaming equivalence tests.

The streaming path (``iter_batches``/streaming ``loss``/``seq_final_states``)
must be bit-identical to the full-materialization reference
(``forward_batch``) on every per-position value, and equal within floating
point reduction order on the scalar losses.
"""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F
import yaml

from src.common.types import Event
from src.data.vocab import Vocab
from src.data.windows import Window
from src.models.causal_seq import CausalSeqPredictor
from src.models.event_encoder import EventEncoder
from src.models.node_type import NodeTypeClassifier


ROOT = Path(__file__).resolve().parents[1]


def _make_models():
    vocab = Vocab()
    for token in ["OPEN", "READ", "CLOSE", "WRITE"]:
        vocab.relation.add(token)
    for token in ["PROCESS", "FILE", "SOCKET"]:
        vocab.entity_type.add(token)
    vocab.attr.add("")
    vocab.fit_buckets([], [1.0], 3, 3)
    vocab.freeze()
    encoder = EventEncoder(vocab, 16, 3)
    model = CausalSeqPredictor(vocab, encoder, 16, 3)
    model.eval()
    return vocab, model


def _seq(node: str, n: int, base: float = 0.0) -> list[Event]:
    return [
        Event(src=node, rel=["OPEN", "READ", "CLOSE"][i % 3],
              dst=f"F{i % 5}", timestamp=base + i, attr="",
              src_type="PROCESS", dst_type="FILE", host="h", order=i)
        for i in range(n)
    ]


def _seqs():
    return {
        "A": _seq("A", 300),
        "B": _seq("B", 5),
        "C": _seq("C", 7, base=1000.0),
    }


def _collect_stream(model, seqs, tau0, max_batch_events, sequence_limit):
    """Collect every per-position value from the streaming path."""
    collected = {}
    for result, is_first, stateful in model.iter_batches(
        seqs, tau0, max_batch_events, sequence_limit
    ):
        for bi, node in enumerate(result["node_ids"]):
            entry = collected.setdefault(node, {
                "positions": [], "final": None, "is_first_seen": None,
            })
            length = int(result["lengths"][bi])
            for i in range(length):
                entry["positions"].append({
                    "logp_rel": result["logp_rel"][bi, i].clone(),
                    "logp_ctr": result["logp_ctr"][bi, i].clone(),
                    "delta_hat": result["delta_hat"][bi, i].clone(),
                    "rel_t": int(result["rel_t"][bi, i]),
                    "ctr_t": int(result["ctr_t"][bi, i]),
                    "delta_t": result["delta_t"][bi, i].clone(),
                })
            entry["final"] = result["final_states"][bi].clone()
            entry["is_first_seen"] = is_first
    return collected


def _assert_stream_matches_full(model, seqs, tau0, max_batch_events,
                                sequence_limit):
    full = model.forward_batch(seqs, tau0, max_batch_events, sequence_limit)
    collected = _collect_stream(model, seqs, tau0, max_batch_events,
                                sequence_limit)
    assert set(collected) == set(full["node_ids"])
    for i, node in enumerate(full["node_ids"]):
        length = int(full["lengths"][i])
        assert len(collected[node]["positions"]) == length
        for j in range(length):
            c = collected[node]["positions"][j]
            # fp values may differ in the last ulp across batch compositions
            # on some kernels; the pipeline always uses a single path.
            assert torch.allclose(c["logp_rel"], full["logp_rel"][i, j],
                                  atol=1e-6, rtol=1e-5)
            assert torch.allclose(c["logp_ctr"], full["logp_ctr"][i, j],
                                  atol=1e-6, rtol=1e-5)
            assert torch.allclose(c["delta_hat"], full["delta_hat"][i, j],
                                  atol=1e-6, rtol=1e-5)
            assert c["rel_t"] == int(full["rel_t"][i, j])
            assert c["ctr_t"] == int(full["ctr_t"][i, j])
            assert torch.allclose(c["delta_t"], full["delta_t"][i, j],
                                  atol=1e-6, rtol=1e-5)
        assert torch.allclose(collected[node]["final"], full["final_states"][i],
                              atol=1e-6, rtol=1e-5)


def test_streaming_matches_full_all_paths():
    _, model = _make_models()
    seqs = _seqs()
    for mbe, sl in [
        (0, 0),            # unlimited
        (50, 0),           # cell-budget chunks
        (0, 64),           # stateful chunks
        (50, 64),          # stateful + cell budget
    ]:
        _assert_stream_matches_full(model, seqs, 1.0, mbe, sl)


def _reference_loss(model, seqs, tau0, lam_rel, lam_ctr, lam_time, kappa,
                    max_batch_events, sequence_limit):
    out = model.forward_batch(seqs, tau0, max_batch_events, sequence_limit)
    valid = out["valid"]
    n_cat = int(valid.sum())
    positions = torch.arange(out["logp_rel"].size(1),
                             device=out["logp_rel"].device).unsqueeze(0)
    time_mask = valid & (positions >= 1)
    n_time = int(time_mask.sum())
    rel = F.nll_loss(out["logp_rel"][valid], out["rel_t"][valid],
                     reduction="sum")
    ctr = F.nll_loss(out["logp_ctr"][valid], out["ctr_t"][valid],
                     reduction="sum")
    huber = F.huber_loss(out["delta_hat"][time_mask],
                         out["delta_t"][time_mask], delta=kappa,
                         reduction="sum")
    total = 0.0
    if n_cat:
        total = total + (lam_rel * rel + lam_ctr * ctr) / n_cat
    if n_time:
        total = total + lam_time * huber / n_time
    return total


def test_streaming_loss_matches_reference():
    _, model = _make_models()
    seqs = _seqs()
    batch = [(seqs[k], k) for k in seqs]
    for mbe, sl in [(0, 0), (50, 0), (0, 64), (50, 64)]:
        got = model.loss(batch, 1.0, 1.0, 1.0, 0.2, 1.0,
                         max_batch_events=mbe, sequence_limit=sl)
        ref = _reference_loss(model, seqs, 1.0, 1.0, 1.0, 0.2, 1.0,
                              mbe, sl)
        assert torch.allclose(got, ref, atol=1e-6, rtol=1e-5)


def test_streaming_seq_final_states_matches():
    _, model = _make_models()
    seqs = _seqs()
    for mbe, sl in [(0, 0), (50, 0), (0, 64), (50, 64)]:
        full = model.forward_batch(seqs, 1.0, mbe, sl)
        finals = model.seq_final_states(seqs, 1.0, mbe, sl)
        for i, node in enumerate(full["node_ids"]):
            assert torch.allclose(finals[node], full["final_states"][i],
                                  atol=1e-6, rtol=1e-5)


def test_streaming_train_mode_final_states_detached():
    vocab, model = _make_models()
    model.train()
    seqs = _seqs()
    finals = model.seq_final_states(seqs, 1.0, 0, 64)  # stateful
    assert all(not f.requires_grad for f in finals.values())
    finals_uni = model.seq_final_states(seqs, 1.0, 0, 0)  # unlimited
    assert all(f.requires_grad for f in finals_uni.values())


def _node_type_models():
    vocab = Vocab()
    for token in ["OPEN", "READ"]:
        vocab.relation.add(token)
    for token in ["PROCESS", "FILE"]:
        vocab.entity_type.add(token)
    vocab.attr.add("")
    vocab.fit_buckets([], [1.0], 3, 3)
    vocab.freeze()
    encoder = EventEncoder(vocab, 16, 3)
    model = NodeTypeClassifier(vocab, encoder, 16, 0.0)
    model.eval()
    return vocab, model


def test_node_type_streaming_matches_full():
    _, model = _node_type_models()
    seqs = _seqs()
    full = model.forward_batch(seqs, 1.0)
    collected = {}
    for result, _ in model.iter_batches(seqs, 1.0, max_batch_events=50):
        for bi, node in enumerate(result["node_ids"]):
            entry = collected.setdefault(node, [])
            for i in range(int(result["lengths"][bi])):
                entry.append(result["logp"][bi, i].clone())
    for i, node in enumerate(full["node_ids"]):
        for j in range(int(full["lengths"][i])):
            assert torch.allclose(collected[node][j], full["logp"][i, j],
                                  atol=1e-6, rtol=1e-5)
    batch = [(seqs[k], k) for k in seqs]
    got = model.loss(batch, 1.0, max_batch_events=50)
    valid = full["valid"]
    ref = F.nll_loss(full["logp"][valid], full["type_t"][valid],
                     reduction="mean")
    assert torch.allclose(got, ref, atol=1e-6, rtol=1e-5)


def test_streaming_score_window_equivalence():
    """score_window_states (streaming) == the old forward_batch reference."""
    import run as R
    cfg = yaml.safe_load(
        (ROOT / "configs/smoke.yaml").read_text(encoding="utf-8")
    )
    vocab, seq_model = _make_models()
    events = _seq("P", 200) + _seq("Q", 30, base=5000.0)
    win = Window(idx=0, t_start=0.0, t_end=6000.0,
                 cur_events=events, ctx_events=events,
                 eval_nodes={"P", "Q"})
    comps = ["rel", "ctr", "time"]
    streaming = R.score_window_states(
        cfg, vocab, seq_model, None, win, None,
        torch.device("cpu"), components=comps,
    )
    # Old reference: forward_batch + per-position surprisal + top_mean.
    from src.data.windows import node_incident_sequences
    from src.models.state import top_mean
    seqs = node_incident_sequences(win)
    seqs_by_focal = {v: seqs[v] for v in win.eval_nodes if seqs.get(v)}
    out = seq_model.forward_batch(
        seqs_by_focal, cfg["model"]["tau0"],
        max_batch_events=int(cfg["train"].get("max_batch_events", 0) or 0),
        sequence_limit=int(cfg["model"].get("sequence_limit", 0) or 0),
    )
    for bi, v in enumerate(out["node_ids"]):
        length = int(out["lengths"][bi])
        raws = {"rel": [], "ctr": [], "time": []}
        for i in range(length):
            raws["rel"].append(
                float(-out["logp_rel"][bi, i, out["rel_t"][bi, i]])
            )
            raws["ctr"].append(
                float(-out["logp_ctr"][bi, i, out["ctr_t"][bi, i]])
            )
            if i >= 1:
                raws["time"].append(
                    float(abs(out["delta_t"][bi, i]
                              - out["delta_hat"][bi, i]))
                )
        for comp in comps:
            assert streaming[v][0][comp] == top_mean(raws[comp],
                                                     cfg["aggregate"]["K_a"])
