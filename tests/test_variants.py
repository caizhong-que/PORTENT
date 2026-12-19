"""Tests for the Table 3/4 controlled variants and Table 6 cache policies."""
from __future__ import annotations

import numpy as np
import torch

from src.cache.store import LayerwiseCache, Layer0Cache, OneHopCache
from src.common.types import Event
from src.data.vocab import Vocab
from src.data.windows import Window
from src.models.causal_seq import CausalSeqPredictor
from src.models.event_encoder import EventEncoder
from src.models.forecaster import (
    LSTMForecaster,
    MovingAverageForecaster,
    ResidualScorer,
    TrendForecaster,
)
from src.models.masked_graph import MaskedGraphPredictor, stable_mask_group
from src.models.node_type import NodeTypeClassifier
from src.models.state import BenignCalibrator, build_state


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
    seq_model = CausalSeqPredictor(vocab, encoder, 16, 3)
    graph_model = MaskedGraphPredictor(
        vocab, encoder, 16, 16, 16, 2, 4, 3, 0.001
    )
    seq_model.eval()
    graph_model.eval()
    return vocab, seq_model, graph_model


def test_build_state_components_and_mask():
    calibrators = {
        c: BenignCalibrator([0.1, 0.2, 0.3])
        for c in ["rel", "ctr", "time", "graph"]
    }
    raw = {"rel": 0.25, "ctr": None, "time": 0.15}
    st = build_state(
        raw, calibrators, (0, "h", "P"), 60.0,
        components=["rel", "ctr", "time"], include_mask=True,
    )
    assert st.vec.shape == (6,)
    assert st.z.shape == (3,)
    assert st.b[1] == 0.0 and st.z[1] == 0.5
    st_nomask = build_state(
        raw, calibrators, (0, "h", "P"), 60.0,
        components=["rel", "ctr", "time"], include_mask=False,
    )
    assert st_nomask.vec.shape == (3,)
    assert torch.allclose(
        torch.as_tensor(st_nomask.vec), torch.as_tensor(st_nomask.z)
    )


def test_benign_calibrator_uses_midrank_for_ties():
    cal = BenignCalibrator([1.0, 2.0, 3.0, 3.0])
    # At the tied reference maximum m=2: z=(2+1+0.5)/5=0.7.
    assert np.isclose(cal(3.0), 0.7)
    # Above the reference maximum: z=(4+0+0.5)/5=0.9.
    assert np.isclose(cal(4.0), 0.9)
    # Below the reference minimum: z=(0+0+0.5)/5=0.1.
    assert np.isclose(cal(0.0), 0.1)


def test_benign_calibrator_constant_reference_is_neutral():
    cal = BenignCalibrator([5.0, 5.0, 5.0])
    assert np.isclose(cal(5.0), 0.5)
    assert np.isclose(cal(6.0), 7.0 / 8.0)
    assert np.isclose(cal(np.nan), 0.5)
    assert BenignCalibrator([np.nan, 1.0, 2.0]).N == 2


def test_residual_scorer_variants():
    resids = torch.randn(20, 4, dtype=torch.float64).numpy()
    r = torch.randn(4, dtype=torch.float64).numpy()
    eucl = ResidualScorer.fit(resids, 1e-3, variant="euclidean")
    mah = ResidualScorer.fit(resids, 1e-3, variant="mahalanobis")
    unc = ResidualScorer.fit(resids, 1e-3, variant="uncentered_mahalanobis")
    assert abs(eucl.score(r) - float(
        (r - resids.mean(axis=0)) @ (r - resids.mean(axis=0))
    ) ** 0.5) < 1e-9
    assert mah.score(r) != unc.score(r)


def test_forecaster_variants_shapes():
    B, h, J = 4, 3, 6
    vecs = torch.randn(B, h, J)
    gaps = torch.randn(B, h, 1)
    cur = torch.randn(B, 1)
    for cls in (TrendForecaster, LSTMForecaster):
        model = cls(J, 8)
        out = model(vecs, gaps, cur)
        assert out.shape == (B, J)
    ma = MovingAverageForecaster(J)
    out = ma(vecs, gaps, cur)
    assert out.shape == (B, J)
    assert torch.allclose(out, vecs.mean(dim=1))


def test_node_type_classifier_trains_and_scores():
    vocab, _, graph_model = _make_models()
    encoder = graph_model.encoder
    model = NodeTypeClassifier(vocab, encoder, 16, 0.0)
    seqs = {
        "P1": [
            Event(src="P1", rel="OPEN", dst="F1", timestamp=1.0, attr="",
                  src_type="PROCESS", dst_type="FILE", host="h", order=1),
            Event(src="P1", rel="READ", dst="F1", timestamp=2.0, attr="",
                  src_type="PROCESS", dst_type="FILE", host="h", order=2),
        ],
        "F1": [
            Event(src="P1", rel="OPEN", dst="F1", timestamp=1.0, attr="",
                  src_type="PROCESS", dst_type="FILE", host="h", order=1),
        ],
    }
    batch = [(seqs[k], k) for k in seqs]
    opt = torch.optim.AdamW(model.parameters(), lr=0.05)
    first = float(model.loss(batch, 1.0))
    for _ in range(5):
        opt.zero_grad()
        loss = model.loss(batch, 1.0)
        loss.backward()
        opt.step()
    last = float(model.loss(batch, 1.0))
    assert last < first
    out = model.forward_batch(seqs, 1.0)
    assert set(out["node_ids"]) == {"P1", "F1"}
    assert out["logp"].shape[0] == 2
    assert out["logp"].shape[-1] == len(vocab.entity_type)


def test_unmasked_graph_changes_outputs():
    vocab, seq_model, graph_model = _make_models()
    events = [
        Event(src="P1", rel="OPEN", dst="F1", timestamp=1.0, attr="",
              src_type="PROCESS", dst_type="FILE", host="h", order=1),
        Event(src="P1", rel="READ", dst="F1", timestamp=2.0, attr="",
              src_type="PROCESS", dst_type="FILE", host="h", order=2),
    ]
    win = Window(idx=0, t_start=0.0, t_end=60.0,
                 cur_events=events, ctx_events=events,
                 eval_nodes={"P1", "F1"})
    seqs = {"P1": events, "F1": events}
    mask_b = 0
    targets = {e.src for e in events if stable_mask_group(e, 4) == mask_b}
    targets |= {e.dst for e in events if stable_mask_group(e, 4) == mask_b}
    masked, _, _ = graph_model(win, mask_b, seqs, seq_model, 1.0,
                               targets, 4)
    unmasked, _, _ = graph_model(win, mask_b, seqs, seq_model, 1.0,
                                 targets, 4, unmasked=True)
    assert not torch.allclose(masked, unmasked, atol=1e-6)


def test_layerwise_vs_onehop_cache():
    """Layerwise reuse preserves outputs; the one-hop heuristic can go stale."""
    vocab, seq_model, graph_model = _make_models()
    e1 = Event(src="P1", rel="OPEN", dst="F1", timestamp=1.0, attr="",
               src_type="PROCESS", dst_type="FILE", host="h", order=1)
    e2 = Event(src="F1", rel="READ", dst="F2", timestamp=2.0, attr="",
               src_type="FILE", dst_type="FILE", host="h", order=2)
    e4 = Event(src="X", rel="OPEN", dst="F9", timestamp=1.0, attr="",
               src_type="PROCESS", dst_type="FILE", host="h", order=4)
    win1 = Window(idx=0, t_start=0.0, t_end=60.0,
                  cur_events=[e1, e2, e4], ctx_events=[e1, e2, e4],
                  eval_nodes={"P1", "F1", "F2", "X", "F9"})
    e3 = Event(src="F1", rel="WRITE", dst="F3", timestamp=3.0, attr="",
               src_type="FILE", dst_type="FILE", host="h", order=3)
    win2 = Window(idx=1, t_start=0.0, t_end=63.0,
                  cur_events=[e1, e2, e3, e4],
                  ctx_events=[e1, e2, e3, e4],
                  eval_nodes={"P1", "F1", "F2", "F3", "X", "F9"})

    B_g = 4
    groups = {stable_mask_group(e, B_g) for e in (e1, e2, e3)}
    mask_b = next(g for g in range(B_g) if g not in groups)

    def targets_of(win):
        t = {e.src for e in win.cur_events
             if stable_mask_group(e, B_g) == mask_b}
        t |= {e.dst for e in win.cur_events
              if stable_mask_group(e, B_g) == mask_b}
        return t

    seqs1 = {v: [e for e in win1.cur_events if v in (e.src, e.dst)]
             for v in win1.eval_nodes}
    seqs2 = {v: [e for e in win2.cur_events if v in (e.src, e.dst)]
             for v in win2.eval_nodes}

    fresh, _, _ = graph_model(win2, mask_b, seqs2, seq_model, 1.0,
                              targets_of(win2), B_g)

    cache = LayerwiseCache(2)
    graph_model(win1, mask_b, seqs1, seq_model, 1.0,
                targets_of(win1), B_g, cache=cache,
                cfg_id="cfg", window_idx=0)
    cached, _, _ = graph_model(win2, mask_b, seqs2, seq_model, 1.0,
                               targets_of(win2), B_g, cache=cache,
                               cfg_id="cfg", window_idx=1)
    assert torch.allclose(cached, fresh, atol=1e-5)
    assert cache.stats["L1_hit"] > 0
    assert cache.stats["L2_hit"] > 0

    onehop_cache = OneHopCache(2)
    graph_model(win1, mask_b, seqs1, seq_model, 1.0,
                targets_of(win1), B_g, cache=onehop_cache,
                cfg_id="cfg", window_idx=0)
    onehop, _, _ = graph_model(win2, mask_b, seqs2, seq_model, 1.0,
                               targets_of(win2), B_g, cache=onehop_cache,
                               cfg_id="cfg", window_idx=1)
    assert not torch.allclose(onehop, fresh, atol=1e-5)
    assert onehop_cache.stats["L1_hit"] > cache.stats["L1_hit"]


def test_layer0_cache_preserves_outputs():
    """L0-only policy: hits skip the GRU encoding, L1+ always recomputes."""
    vocab, seq_model, graph_model = _make_models()
    e1 = Event(src="P1", rel="OPEN", dst="F1", timestamp=1.0, attr="",
               src_type="PROCESS", dst_type="FILE", host="h", order=1)
    e2 = Event(src="F1", rel="READ", dst="F2", timestamp=2.0, attr="",
               src_type="FILE", dst_type="FILE", host="h", order=2)
    e4 = Event(src="X", rel="OPEN", dst="F9", timestamp=1.0, attr="",
               src_type="PROCESS", dst_type="FILE", host="h", order=4)
    win1 = Window(idx=0, t_start=0.0, t_end=60.0,
                  cur_events=[e1, e2, e4], ctx_events=[e1, e2, e4],
                  eval_nodes={"P1", "F1", "F2", "X", "F9"})
    e3 = Event(src="F1", rel="WRITE", dst="F3", timestamp=3.0, attr="",
               src_type="FILE", dst_type="FILE", host="h", order=3)
    win2 = Window(idx=1, t_start=0.0, t_end=63.0,
                  cur_events=[e1, e2, e3, e4], ctx_events=[e1, e2, e3, e4],
                  eval_nodes={"P1", "F1", "F2", "F3", "X", "F9"})
    B_g = 4
    groups = {stable_mask_group(e, B_g) for e in (e1, e2, e3)}
    mask_b = next(g for g in range(B_g) if g not in groups)

    def targets_of(win):
        t = {e.src for e in win.cur_events
             if stable_mask_group(e, B_g) == mask_b}
        t |= {e.dst for e in win.cur_events
              if stable_mask_group(e, B_g) == mask_b}
        return t

    seqs1 = {v: [e for e in win1.cur_events if v in (e.src, e.dst)]
             for v in win1.eval_nodes}
    seqs2 = {v: [e for e in win2.cur_events if v in (e.src, e.dst)]
             for v in win2.eval_nodes}
    fresh, _, _ = graph_model(win2, mask_b, seqs2, seq_model, 1.0,
                              targets_of(win2), B_g)
    cache = Layer0Cache(2)
    graph_model(win1, mask_b, seqs1, seq_model, 1.0,
                targets_of(win1), B_g, cache=cache,
                cfg_id="cfg", window_idx=0)
    cached, _, _ = graph_model(win2, mask_b, seqs2, seq_model, 1.0,
                               targets_of(win2), B_g, cache=cache,
                               cfg_id="cfg", window_idx=1)
    assert torch.allclose(cached, fresh, atol=1e-5)
    assert cache.stats["L0_hit"] > 0
    assert cache.stats["L1_total"] == 0


def test_edge_descriptors_match_reference_and_keep_direction():
    """P1-2: once-per-window raw edges + per-mask descriptors stay
    bit-identical to the reference, and the descriptor keeps the in/out
    direction (0/1) distinct."""
    import math

    import numpy as np

    from src.cache.signature import fbits

    vocab, seq_model, graph_model = _make_models()
    e1 = Event(src="P1", rel="OPEN", dst="F1", timestamp=1.0, attr="",
               src_type="PROCESS", dst_type="FILE", host="h", order=1)
    e2 = Event(src="F1", rel="READ", dst="P1", timestamp=2.0, attr="",
               src_type="FILE", dst_type="PROCESS", host="h", order=2)
    win = Window(idx=0, t_start=0.0, t_end=60.0,
                 cur_events=[e1, e2], ctx_events=[e1, e2],
                 eval_nodes={"P1", "F1"})
    nodes, idx, _ = graph_model._collect_nodes(win)
    B_g = 4

    def reference(mask_b):
        by_node = {n: [] for n in nodes}
        cur_ids = {id(e) for e in win.cur_events}
        edges, node_max_ts = [], {}
        for e in win.ctx_events:
            meta = graph_model._ev_meta.get(id(e))
            if meta is None:
                meta = (graph_model.vocab.relation.encode(e.rel),
                        graph_model.vocab.attr.encode(e.attr),
                        stable_mask_group(e, B_g))
                graph_model._ev_meta[id(e)] = meta
            group = meta[2] if id(e) in cur_ids else -1
            if group == mask_b:
                continue
            ts32 = np.float32(e.timestamp)
            for focal, direction, counter in (
                (e.src, 0, e.dst), (e.dst, 1, e.src)
            ):
                if focal in idx and counter in idx:
                    edges.append(
                        (focal, counter, direction, meta[0], meta[1], ts32)
                    )
                    prev = node_max_ts.get(focal)
                    if prev is None or ts32 > prev:
                        node_max_ts[focal] = ts32
        for focal, counter, direction, rel_id, attr_id, ts32 in edges:
            age = float(np.float32(node_max_ts[focal] - ts32))
            omega = float(np.float32(math.exp(-graph_model.gamma * age)))
            by_node[focal].append(
                (counter, (int(direction), rel_id, attr_id,
                           fbits(age), fbits(omega)))
            )
        return by_node

    dirs_seen = set()
    for mask_b in range(B_g):
        got = graph_model._node_edge_descriptors(
            win, mask_b, nodes, idx, B_g, False
        )
        ref = reference(mask_b)
        assert set(got) == set(ref)
        for n in nodes:
            assert len(got[n]) == len(ref[n])
            for a, b in zip(got[n], ref[n]):
                assert a == b
                dirs_seen.add(a[1][0])
    assert dirs_seen == {0, 1}
