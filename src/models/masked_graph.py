"""Masked Relational-Temporal Graph Predictor (Section 4.3, Equation 1).

Current-window events are split into B_g disjoint mask groups by a stable hash
of the normalized event record. For masking view b, G_t^{(-b)} removes M_{t,b}
from BOTH the edge multiset AND all event-derived node features (sequences,
counts, temporal summaries). Static entity attributes remain.

The forward pass is vectorized with PyG scatter; layerwise caching is optional
and must be decision-preserving.
"""
from __future__ import annotations

import hashlib
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.utils import scatter

from ..cache.signature import (
    edge_descriptor,
    fbits,
    layer0_signature,
    layer_signature,
)
from ..cache.store import LayerwiseCache
from ..common.types import Event
from ..data.vocab import Vocab, path_class_of
from ..data.windows import Window
from ..common.prof import PROF
from .event_encoder import EventEncoder

# Diagnostic: `PORTENT_NO_ID_CACHE=1` stops the three caches that are keyed by
# object identity - `_ev_meta` (per event), `_edge_cache` and `_raw_edge_cache`
# (per window) - from ever hitting. Object ids are recycled once the original
# object is freed, so a stale hit returns another event's or another window's
# data. Only the graph branch uses these, which is why a run-to-run
# disagreement shows up in the `graph` component alone. Slow; diagnostic only.
_NO_ID_CACHE = os.environ.get("PORTENT_NO_ID_CACHE", "") == "1"


def stable_mask_group(ev: Event, B_g: int) -> int:
    """Deterministic assignment of an event to one of B_g groups."""
    key = f"{ev.src}|{ev.rel}|{ev.dst}|{ev.timestamp:.6f}|{ev.attr}|{ev.order}"
    h = hashlib.blake2b(key.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(h, "big") % max(B_g, 1)


class MaskedGraphPredictor(nn.Module):
    def __init__(self, vocab: Vocab, encoder: EventEncoder, seq_hidden: int,
                 attr_dim: int, hidden: int, layers: int,
                 n_age_buckets: int, n_time_buckets: int,
                 gamma: float, dropout: float = 0.1,
                 agg: str = "mean", time_origin: str = "window",
                 setup_reuse: bool = True,
                 edge_incremental: bool = False,
                 edge_aggregation: bool = False,
                 edge_count_aggregation: bool = False,
                 context_rarity_budget: int = 0):
        super().__init__()
        if agg not in ("mean", "max", "last"):
            raise ValueError(f"unknown graph aggregation {agg!r}")
        if time_origin not in ("window", "epoch"):
            raise ValueError(f"unknown graph time origin {time_origin!r}")
        self.vocab = vocab
        self.encoder = encoder
        self.gamma = gamma
        self.agg = agg
        # "window" anchors edge timestamps to the window start before the
        # float32 cast (exact ages); "epoch" keeps the legacy absolute cast,
        # which quantises ages to the 128-s float32 grid at 1.5e9.
        self.time_origin = time_origin
        # Ablation switch for the two mask-invariant setup shortcuts
        # (`_collect_nodes` memo and encoding only the nodes that have
        # current-window events). False reproduces the pre-optimisation path
        # exactly, so the effect can be measured with the stage profiler.
        self.setup_reuse = bool(setup_reuse)
        # Incremental directed-edge table: carry the previous window's arrays
        # forward and only resolve the events that newly entered the context.
        # Consecutive contexts overlap by 99.3% of their edges on CADETS, so
        # the per-event Python pass over ~100k events collapses to the ~700
        # that are actually new. Output is bit-identical (see
        # tests/test_edge_incremental.py); False reproduces the full rebuild.
        self.edge_incremental = bool(edge_incremental)
        # Collapse directed edge rows that are identical in every column that
        # feeds the message - (focal, counter, direction, rel, attr, ts) - and
        # inside the same mask group, carrying the multiplicity as a count.
        # Identical rows produce identical messages, so a count-weighted mean
        # over the collapsed rows equals the mean over the original rows
        # exactly; on CADETS 4/12 this removes 59% of the rows (2.46x). The
        # mask group has to stay in the key, otherwise rows that different
        # views are supposed to hide separately would be merged.
        self.edge_aggregation = bool(edge_aggregation)
        # Collapse repeated events that share (src, dst, rel, attr, mask group)
        # even when their timestamps differ.  Binder floods emit hundreds of
        # thousands of RECVFROM events in one 15-s window from a handful of
        # edges; the count field preserves the multiplicity while the graph
        # keeps one representative timestamp per edge.
        self.edge_count_aggregation = bool(edge_count_aggregation)
        # Optional rarity-ranked context selection, applied at graph
        # construction rather than in the windowizer: the benign frequency
        # tables only exist after the vocab is built, which happens after the
        # windows are materialised. 0 disables it and keeps every context
        # event the windowizer produced.
        #
        # The window just closed is always kept (its events are the masked
        # targets), and the rest of the budget goes to the rarest events under
        # the benign (relation, counterpart-type) distribution. Measured
        # offline, that keeps 100% of the context belonging to positive
        # entities at half the budget, against 44-65% for keeping the newest
        # events (`outputs/_audit/importance_selection.md`).
        self.context_rarity_budget = int(context_rarity_budget)
        self._inc_ctx: list | None = None
        self._inc_arr: dict | None = None
        self._inc_ev: dict[int, tuple] = {}
        self._inc_gid: dict[str, int] = {}
        self._inc_B_g: int | None = None
        self._inc_ev_max = 1_000_000
        self._inc_gid_max = 2_000_000
        # Diagnostics: how often the overlap could be used.
        self.inc_reused = 0
        self.inc_rebuilt = 0
        self.layers = layers
        self.hidden = hidden
        d = encoder.E_r.embedding_dim
        self._B_g = 4

        self.attr_embed = nn.Embedding(len(vocab.entity_type), attr_dim,
                                       padding_idx=0)
        self.z_dim = 4  # count, in, out, span
        h0_in = attr_dim + seq_hidden + self.z_dim
        self.h0_proj = nn.Linear(h0_in, hidden)

        self.E_age = nn.Embedding(n_age_buckets + 1, d)
        msg_in = hidden + d + d + d  # h_u || E_r || E_a || E_age
        self.phi_in = nn.ModuleList(
            [nn.Linear(msg_in, hidden) for _ in range(layers)])
        self.phi_out = nn.ModuleList(
            [nn.Linear(msg_in, hidden) for _ in range(layers)])
        self.W_s = nn.ModuleList(
            [nn.Linear(hidden, hidden) for _ in range(layers)])
        self.W_m = nn.ModuleList(
            [nn.Linear(hidden, hidden) for _ in range(layers)])
        self.drop = nn.Dropout(dropout)

        dec_in = hidden + attr_dim
        self.head_rel = nn.Linear(dec_in, len(vocab.relation))
        self.head_role = nn.Linear(dec_in, 3)
        self.head_ctr = nn.Linear(dec_in, len(vocab.entity_type))
        self.head_time = nn.Linear(dec_in, n_time_buckets + 1)
        self.n_age_buckets = n_age_buckets
        self.n_time_buckets = n_time_buckets
        self._edge_cache: dict[tuple, dict] = {}
        # Per-window raw directed-edge table shared across mask views (built
        # once per window; see _raw_edge_rows).
        self._raw_edge_cache: dict[tuple, dict] = {}
        # Per-event metadata cache (rel/attr ids + mask group) reused across
        # windows: events are immutable, so vocab encodings and the stable
        # mask group never change. Bounded so long corpora do not accumulate
        # an unbounded dict (~150B/event); cleared if B_g changes.
        self._ev_meta: dict[int, tuple[int, int, int]] = {}
        self._ev_meta_max = 0 if _NO_ID_CACHE else 1_000_000
        self._ev_meta_B_g: int | None = None
        # Window-id keyed memo of _collect_nodes (mask-invariant).
        self._nodes_cache: dict[int, tuple] = {}
        # Set by _edge_tensors: whether the row set is still the interleaved
        # (actor->object, object->actor) pairing.
        self._paired_edges = False
        # Boundary of the direction-sorted layout left by edge aggregation:
        # rows [:_dir0] are actor->object, [_dir0:] are object->actor. None
        # means the table is either interleaved (see _paired_edges) or in some
        # other order that needs the general two-GEMM path.
        self._dir0: int | None = None

    # ------------------------------------------------------------------ #
    def _age_bucket_tensor(self, age: torch.Tensor) -> torch.Tensor:
        bucket = torch.floor(torch.log1p(age.clamp(min=0.0))).long()
        return bucket.clamp(max=self.n_age_buckets)

    def _edge_embeddings(self, rel: torch.Tensor, attr: torch.Tensor,
                         age: torch.Tensor) -> tuple:
        """Relation / attribute / age embeddings for one edge set.

        These depend only on the edge table, not on the layer index, so with
        the layerwise cache disabled (the default) the caller builds them once
        per view instead of once per layer.
        """
        return (
            self.encoder.E_r(rel),
            self.encoder.E_a(attr),
            self.E_age(self._age_bucket_tensor(age)),
        )

    def _collect_nodes(
        self, win: Window
    ) -> tuple[list[str], dict[str, int], dict[str, str]]:
        """Node index for a window.

        Depends only on the window, never on the mask view, so it is computed
        once and reused by all B_g views. Building it walks every context
        event's endpoints, which on a 100k-event context mass dominates the
        per-view setup cost.
        """
        key = id(win)
        if self.setup_reuse:
            hit = None if _NO_ID_CACHE else self._nodes_cache.get(key)
            if hit is not None:
                return hit[:3]
        # NOTE: `list(set_union)` iterates in hash order, which Python
        # randomises per process, so the node index is not stable across runs.
        # Sorting it was tried on 10/16 and did NOT remove the run-to-run
        # disagreement in `base_score` (1.06e-01 before, 1.06e-01 after), so
        # the cause lies elsewhere and the change was reverted.
        nodes = list(
            win.eval_nodes
            | {e.src for e in win.ctx_events}
            | {e.dst for e in win.ctx_events}
        )
        nodes = [n for n in nodes if n != "<NULL>"]
        idx = {n: i for i, n in enumerate(nodes)}
        etype: dict[str, str] = {}
        for e in win.ctx_events + win.cur_events:
            etype.setdefault(e.src, e.src_type)
            etype.setdefault(e.dst, e.dst_type)
        if self.setup_reuse:
            self._nodes_cache.clear()
            self._nodes_cache[key] = (nodes, idx, etype, win)
        return nodes, idx, etype

    def _seq_summary_for_nodes(
        self,
        nodes: list[str],
        node_seqs: dict[str, list[Event]],
        seq_model,
        mask_b: int,
        B_g: int,
        target_nodes: set[str] | None,
        tau0: float,
        sequence_limit: int = 0,
        max_batch_events: int = 0,
        unmasked: bool = False,
        idx: dict[str, int] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, list]]:
        """Return (seq_state, z_summary, None) for a node subset.

        seq_desc is no longer built here: it is only needed for cache
        signatures, which are computed separately in _layer0_signatures.
        """
        dev = self.h0_proj.weight.device
        # `idx` maps node -> position in the *full* node list; `nodes` here may
        # be a subset (the cache path passes only the missing nodes), so the
        # write positions must come from a list local to this call. The two
        # coincide when every node is being encoded, which is the common path.
        local = (
            idx if idx is not None and len(idx) == len(nodes)
            else {n: i for i, n in enumerate(nodes)}
        )
        seq_state = seq_model.q_sos.detach().to(dev).unsqueeze(0).expand(
            len(nodes), -1
        ).contiguous()
        z = torch.zeros((len(nodes), self.z_dim), device=dev)
        to_encode: dict[str, list[Event]] = {}
        z_rows: list[list[float] | None] = [None] * len(nodes)

        # Only nodes that appear in the current window can have a non-empty
        # masked sequence; every other node keeps the static row
        # h0_proj([E_type, q_sos, 0]) that `encode_layer0` builds below. On a
        # 15-s window that is ~85 nodes out of ~9k, so the per-node Python
        # work shrinks by two orders of magnitude without changing a single
        # output value.
        candidates = node_seqs if self.setup_reuse else nodes
        for node in candidates:
            position = local.get(node)
            if position is None:
                continue
            seq = node_seqs.get(node, [])
            if unmasked:
                # Leakage control: target events remain in event-derived
                # inputs (sequence and summary statistics are not corrupted).
                seq_minus = list(seq)
                zero_events = False
            else:
                seq_minus = [
                    ev for ev in seq
                    if stable_mask_group(ev, B_g) != mask_b
                ]
                zero_events = (
                    target_nodes is not None and node in target_nodes
                )
            if sequence_limit and len(seq_minus) > sequence_limit:
                seq_minus = seq_minus[-sequence_limit:]
            if zero_events or not seq_minus:
                continue
            to_encode[node] = seq_minus
            n_in = sum(1 for ev in seq_minus if ev.dst == node)
            n_out = sum(1 for ev in seq_minus if ev.src == node)
            span = seq_minus[-1].timestamp - seq_minus[0].timestamp
            z_rows[position] = [
                len(seq_minus), n_in, n_out, math.log1p(max(0.0, span))
            ]

        if to_encode:
            final_states = seq_model.seq_final_states(
                to_encode, tau0,
                max_batch_events=max_batch_events,
                sequence_limit=sequence_limit,
            )
            for node in to_encode:
                seq_state[local[node]] = final_states[node]
            z_positions = [local[node] for node in to_encode]
            z_rows_used = [z_rows[local[node]] for node in to_encode]
            if z_positions:
                z[z_positions] = torch.tensor(
                    z_rows_used,
                    dtype=torch.float32, device=dev,
                )

        return seq_state, z, None

    def encode_layer0(
        self,
        win: Window,
        mask_b: int,
        node_seqs: dict,
        seq_model,
        tau0: float,
        target_nodes: set[str] | None,
        B_g: int,
        nodes: list[str] | None = None,
        idx: dict[str, int] | None = None,
        etype: dict[str, str] | None = None,
        sequence_limit: int = 0,
        max_batch_events: int = 0,
        unmasked: bool = False,
    ) -> tuple[torch.Tensor, dict[str, int], list[str], dict[str, str]]:
        """Build layer-0 representations for a node subset."""
        if nodes is None:
            nodes, idx, etype = self._collect_nodes(win)
        dev = self.h0_proj.weight.device
        attr_ids = torch.tensor(
            [
                self.vocab.entity_type.encode(etype.get(node, "<UNK>"))
                for node in nodes
            ],
            dtype=torch.long,
            device=dev,
        )
        attr_emb = self.attr_embed(attr_ids)
        seq_state, z, _ = self._seq_summary_for_nodes(
            nodes, node_seqs, seq_model, mask_b, B_g, target_nodes, tau0,
            sequence_limit=sequence_limit,
            max_batch_events=max_batch_events,
            unmasked=unmasked,
            idx=idx,
        )
        H0 = self.h0_proj(torch.cat([attr_emb, seq_state, z], dim=-1))
        return H0, idx, nodes, etype

    def _edge_tensors(
        self,
        win: Window,
        mask_b: int,
        idx: dict[str, int],
        B_g: int,
        unmasked: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor,
               torch.Tensor, torch.Tensor, torch.Tensor]:
        """Build directed edge arrays once per window, then filter by mask."""
        dev = self.h0_proj.weight.device
        key = (id(win), B_g, bool(unmasked))
        bundle = None if _NO_ID_CACHE else self._edge_cache.get(key)
        if bundle is None:
            if not _NO_ID_CACHE:
                self._edge_cache.clear()
            # See _raw_edge_rows: absolute epoch seconds do not survive a
            # float32 cast (128-s grid at 1.5e9), and only age differences of
            # these timestamps are used, so anchor them to the window start.
            t_ref = (
                float(win.t_start) if self.time_origin == "window" else 0.0
            )
            arr = self._edge_arrays(win, idx, B_g, t_ref)
            bundle = {
                "focal": torch.as_tensor(arr["focal"], device=dev),
                "counter": torch.as_tensor(arr["counter"], device=dev),
                "direction": torch.as_tensor(arr["direction"], device=dev),
                "rel": torch.as_tensor(arr["rel"], device=dev),
                "attr": torch.as_tensor(arr["attr"], device=dev),
                "ts": torch.as_tensor(arr["ts"], device=dev),
                "mask": torch.as_tensor(arr["group"], device=dev),
                "count": torch.as_tensor(arr["count"], device=dev),
            }
            bundle["_win"] = win          # hold a ref: id reuse
            self._edge_cache[key] = bundle

        if unmasked:
            keep = torch.ones_like(bundle["mask"], dtype=torch.bool)
        else:
            keep = bundle["mask"] != mask_b
        if not bool(keep.any()):
            self._paired_edges = False
            return (
                torch.empty(0, dtype=torch.long, device=dev),
                torch.empty(0, dtype=torch.long, device=dev),
                torch.empty(0, dtype=torch.long, device=dev),
                torch.empty(0, dtype=torch.long, device=dev),
                torch.empty(0, dtype=torch.long, device=dev),
                torch.empty(0, dtype=torch.float32, device=dev),
                torch.empty(0, dtype=torch.float32, device=dev),
            )

        direction = bundle["direction"][keep]
        # `direction` alternates because the table interleaves the two directed
        # copies of every context event, and the mask filter drops both copies
        # together (one mask group per event). Verify rather than assume: the
        # pairing is what lets the layer update skip half its GEMM work.
        n_rows = int(direction.numel())
        self._paired_edges = bool(
            n_rows > 0 and n_rows % 2 == 0
            and int(direction[0::2].sum()) == 0
            and int(direction[1::2].sum()) == n_rows // 2
        )
        # Aggregation re-sorts the table by direction, which breaks the strict
        # interleaving but leaves the two direction blocks contiguous. Record
        # the boundary so _layer_update can still split the phi GEMM.
        self._dir0 = None
        if not self._paired_edges and n_rows:
            dir0 = int((direction == 0).sum())
            if 0 < dir0 < n_rows and int(direction[:dir0].sum()) == 0 \
                    and int(direction[dir0:].sum()) == n_rows - dir0:
                self._dir0 = dir0
        return (
            bundle["focal"][keep],
            bundle["counter"][keep],
            direction,
            bundle["rel"][keep],
            bundle["attr"][keep],
            bundle["ts"][keep],
            bundle["count"][keep].to(torch.float32),
        )

    def _aggregate(
        self,
        messages: torch.Tensor,
        focal: torch.Tensor,
        age: torch.Tensor,
        num_nodes: int,
        count: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Reduce incident messages onto the focal node.

        ``mean`` keeps the shipped behaviour. ``max`` and ``last`` are the
        pooling variants from ablation ``graph_agg``: a node's aggregate is
        built from its most extreme / most recent incident message instead of
        the average over every edge in the context window. With k incident
        context edges, a single unusual edge contributes 1/k of the mean, so
        the averaged variant attenuates exactly the sparse signal the graph
        branch is meant to expose.
        """
        if self.agg == "mean":
            if count is not None:
                # Aggregated rows stand for `count` identical originals, so the
                # mean over originals is the count-weighted mean over rows.
                num = scatter(
                    messages * count.unsqueeze(-1), focal, dim=0,
                    dim_size=num_nodes, reduce="sum",
                )
                den = scatter(
                    count, focal, dim=0, dim_size=num_nodes, reduce="sum"
                ).clamp(min=1.0)
                return num / den.unsqueeze(-1)
            return scatter(
                messages, focal, dim=0, dim_size=num_nodes, reduce="mean"
            )
        if self.agg == "max":
            return scatter(
                messages, focal, dim=0, dim_size=num_nodes, reduce="max"
            )
        # ``last``: the message of the most recent incident edge, ties
        # averaged. ``age`` is (node_max_ts - ts), so the newest edge has the
        # smallest age.
        min_age = scatter(
            age, focal, dim=0, dim_size=num_nodes, reduce="min"
        )
        weight = (age <= min_age[focal] + 1e-6).to(messages.dtype)
        if count is not None:
            weight = weight * count
        num = scatter(
            messages * weight.unsqueeze(-1), focal, dim=0,
            dim_size=num_nodes, reduce="sum",
        )
        den = scatter(
            weight, focal, dim=0, dim_size=num_nodes, reduce="sum"
        ).clamp(min=1.0)
        return num / den.unsqueeze(-1)

    def _layer_update(
        self,
        ell: int,
        H: torch.Tensor,
        focal: torch.Tensor,
        counter: torch.Tensor,
        direction: torch.Tensor,
        rel: torch.Tensor,
        attr: torch.Tensor,
        age: torch.Tensor,
        omega: torch.Tensor,
        num_nodes: int,
        local_focal: torch.Tensor | None = None,
        missing_full_idx: torch.Tensor | None = None,
        edge_emb: tuple | None = None,
        paired: bool = False,
        dir0: int | None = None,
        count: torch.Tensor | None = None,
    ) -> torch.Tensor:
        dev = H.device
        if edge_emb is None:
            edge_emb = self._edge_embeddings(rel, attr, age)
        rel_emb, attr_emb, age_emb = edge_emb
        msg_in = torch.cat(
            [H[counter], rel_emb, attr_emb, age_emb], dim=-1
        )
        if paired:
            # The table interleaves the two directed copies of each event
            # (even rows actor->object, odd rows object->actor), so only half
            # the rows need phi_out and half need phi_in. Computing both on
            # every row - the general path below - doubles the dominant GEMM
            # for nothing.
            messages = torch.empty(
                (msg_in.shape[0], self.hidden), dtype=msg_in.dtype, device=dev
            )
            messages[0::2] = self.phi_out[ell](msg_in[0::2])
            messages[1::2] = self.phi_in[ell](msg_in[1::2])
        elif dir0 is not None:
            # Same saving on the aggregated table, whose direction blocks are
            # contiguous rather than interleaved.
            messages = torch.empty(
                (msg_in.shape[0], self.hidden), dtype=msg_in.dtype, device=dev
            )
            messages[:dir0] = self.phi_out[ell](msg_in[:dir0])
            messages[dir0:] = self.phi_in[ell](msg_in[dir0:])
        else:
            in_mask = direction == 1
            messages = torch.where(
                in_mask.unsqueeze(-1),
                self.phi_in[ell](msg_in),
                self.phi_out[ell](msg_in),
            )
        messages = messages * omega.unsqueeze(-1)

        if local_focal is None:
            agg = self._aggregate(messages, focal, age, num_nodes, count)
            out = F.relu(
                self.W_s[ell](H) + self.W_m[ell](self.drop(agg))
            )
            return out

        if local_focal.numel() == 0:
            zeros = torch.zeros(
                (missing_full_idx.numel(), self.hidden), device=dev
            )
            return F.relu(
                self.W_s[ell](H[missing_full_idx])
                + self.W_m[ell](zeros)
            )
        agg = self._aggregate(
            messages, local_focal, age, missing_full_idx.numel()
        )
        return F.relu(
            self.W_s[ell](H[missing_full_idx])
            + self.W_m[ell](self.drop(agg))
        )

    def _layer0_signatures(
        self,
        nodes: list[str],
        etype: dict[str, str],
        node_seqs: dict[str, list[Event]],
        mask_b: int,
        B_g: int,
        target_nodes: set[str] | None,
        cfg_id: str,
        sequence_limit: int = 0,
        unmasked: bool = False,
    ) -> dict[str, tuple]:
        sigs: dict[str, tuple] = {}
        for node in nodes:
            seq = node_seqs.get(node, [])
            if unmasked:
                seq_minus = list(seq)
                zero = False
            else:
                seq_minus = [
                    ev for ev in seq
                    if stable_mask_group(ev, B_g) != mask_b
                ]
                zero = target_nodes is not None and node in target_nodes
            if sequence_limit and len(seq_minus) > sequence_limit:
                seq_minus = seq_minus[-sequence_limit:]
            if zero or not seq_minus:
                seq_desc: list = []
                z_desc: tuple = (0.0, 0.0, 0.0, 0.0)
            else:
                seq_desc = []
                for ev in seq_minus:
                    role_src = ev.src == node
                    seq_desc.append((
                        self.vocab.relation.encode(ev.rel),
                        1 if role_src else 2,
                        self.vocab.entity_type.encode(
                            ev.dst_type if role_src else ev.src_type
                        ),
                        self.vocab.attr.encode(ev.attr),
                        self.vocab.path_class.encode(
                            path_class_of(getattr(ev, "obj_path", ""))),
                        fbits(ev.timestamp),
                        ev.order,
                    ))
                n_in = sum(1 for ev in seq_minus if ev.dst == node)
                n_out = sum(1 for ev in seq_minus if ev.src == node)
                span = max(
                    0.0,
                    seq_minus[-1].timestamp - seq_minus[0].timestamp,
                )
                z_desc = (
                    len(seq_minus), n_in, n_out,
                    fbits(math.log1p(span)),
                )
            attr_id = self.vocab.entity_type.encode(
                etype.get(node, "<UNK>")
            )
            sigs[node] = layer0_signature(
                cfg_id, attr_id, seq_desc, z_desc
            )
        return sigs

    @staticmethod
    def _assemble_edges(pidx, didx, rel_all, attr_all, grp_all,
                        ts_all, aggregate: bool = False,
                        ignore_ts: bool = False) -> dict:
        """Directed two-copy table from the admissible-event columns.

        Shared by the full and incremental builders so the two paths cannot
        drift: row order is, for each admissible event in order, the
        (actor -> object) row then the (object -> actor) row.
        """
        keep = (pidx >= 0) & (didx >= 0)
        if not keep.all():
            pidx, didx = pidx[keep], didx[keep]
            rel_all, attr_all = rel_all[keep], attr_all[keep]
            grp_all, ts_all = grp_all[keep], ts_all[keep]
        counts = None
        if aggregate and pidx.size:
            # Collapse identical *events* rather than identical rows, which
            # halves the sort and keeps the two directed copies interleaved
            # (so _layer_update can still split the phi GEMM).
            #
            # np.unique(..., axis=0) is the obvious call and costs 163 ms here
            # against 41 ms for a packed 1-D view of the same key, which is the
            # difference between this being a win and a loss.
            key_cols = [pidx, didx, rel_all, attr_all, grp_all]
            if not ignore_ts:
                key_cols.append(ts_all.view(np.int32))
            key = np.column_stack(key_cols).astype(np.int64)
            packed = np.ascontiguousarray(key).view(
                np.dtype((np.void, key.dtype.itemsize * key.shape[1])))
            _, first, counts = np.unique(
                packed, return_index=True, return_counts=True)
            pidx, didx = pidx[first], didx[first]
            rel_all, attr_all = rel_all[first], attr_all[first]
            grp_all, ts_all = grp_all[first], ts_all[first]
        m = pidx.size
        focal = np.empty(2 * m, dtype=np.int64)
        counter = np.empty(2 * m, dtype=np.int64)
        direction = np.empty(2 * m, dtype=np.int64)
        focal[0::2], focal[1::2] = pidx, didx
        counter[0::2], counter[1::2] = didx, pidx
        direction[0::2], direction[1::2] = 0, 1
        out = {
            "focal": focal,
            "counter": counter,
            "direction": direction,
            "rel": np.repeat(rel_all, 2),
            "attr": np.repeat(attr_all, 2),
            "group": np.repeat(grp_all, 2),
            "ts": np.repeat(ts_all, 2),
        }
        out["count"] = (np.repeat(counts, 2) if counts is not None
                        else np.ones(focal.size, dtype=np.int64))
        return out

    def _edge_arrays(
        self, win: Window, idx: dict[str, int], B_g: int, t_ref: float
    ) -> dict:
        """Directed-edge table for a window, incremental when enabled."""
        ctx = None
        if self.context_rarity_budget > 0:
            ctx = self._rarity_context(win)
        if self.edge_incremental:
            arr = self._edge_arrays_incremental(win, idx, B_g, t_ref, ctx)
            if arr is not None:
                return arr
        return self._edge_arrays_full(win, idx, B_g, t_ref, ctx)

    def _rarity_context(self, win: Window) -> list:
        """Drop the most routine context events, keep the rarest.

        Ranked by the benign (relation, counterpart type) distribution; the
        events of the window just closed are forced to the top so they are
        never selected away. Returns the original list when the context is
        already inside budget or the frequency table is unavailable, so the
        switch degrades to the shipped behaviour rather than to an empty graph.
        """
        ctx = win.ctx_events
        budget = self.context_rarity_budget
        freq = getattr(self.vocab, "pair_freq", None) or {}
        if budget <= 0 or len(ctx) <= budget or not freq:
            return ctx
        total = sum(getattr(self.vocab, "pair_counts", {}).values()) or 1
        eps = 1.0 / (total + len(freq))
        cur = {id(e) for e in win.cur_events}
        score = np.empty(len(ctx), dtype=np.float64)
        for i, e in enumerate(ctx):
            if id(e) in cur:
                score[i] = np.inf
                continue
            p = freq.get(f"{e.rel}|{e.dst_type}")
            score[i] = -np.log(p + eps) if p is not None else -np.log(eps)
        keep_idx = np.argpartition(-score, budget - 1)[:budget]
        keep_idx.sort()
        return [ctx[i] for i in keep_idx]

    def _edge_arrays_incremental(
        self, win: Window, idx: dict[str, int], B_g: int, t_ref: float,
        ctx: list | None = None,
    ) -> dict | None:
        """Reuse the previous window's per-event columns for the overlap.

        Returns None whenever the overlap cannot be established, so the caller
        falls back to a full rebuild rather than risk a silent mismatch.
        """
        # A selected context is not the sliding suffix the reuse test assumes,
        # so hand the caller back to the full rebuild rather than guess.
        if ctx is not None:
            return None
        ctx = win.ctx_events
        n = len(ctx)
        if n == 0:
            return self._edge_arrays_full(win, idx, B_g, t_ref)
        if n > self._inc_ev_max:
            self._inc_ctx = None
            self._inc_arr = None
            self._inc_ev.clear()
            return None
        if self._inc_B_g != B_g:
            # The mask group is a function of B_g, so every cached record and
            # every carried column is stale.
            self._inc_ev.clear()
            self._inc_ctx = None
            self._inc_arr = None
            self._inc_B_g = B_g
        if len(self._inc_gid) > self._inc_gid_max:
            self._inc_gid.clear()
            self._inc_ev.clear()
            self._inc_ctx = None
            self._inc_arr = None

        cur = win.cur_events
        # The events of the window just closed are exactly the ones appended
        # since the last flush, so they are the tail of `ctx`. Everything ahead
        # of them was already in the previous context, in the same order.
        start = max(0, n - len(cur))
        prev_ctx, prev = self._inc_ctx, self._inc_arr
        reused = 0
        if (prev_ctx is not None and prev is not None
                and prev_ctx is not ctx and prev["n"] == len(prev_ctx)):
            # The windowizer only ever drops from the front and appends at the
            # back, so if the overlap is real it is ctx[:start] == prev[-start:].
            # Verify rather than assume: on any doubt we rebuild from scratch.
            guess = start
            if 0 < guess <= min(len(prev_ctx), n):
                base = len(prev_ctx) - guess
                mid = base + guess // 2
                if (ctx[0] is prev_ctx[base]
                        and ctx[guess - 1] is prev_ctx[-1]
                        and ctx[guess // 2] is prev_ctx[mid]
                        and ctx[guess] is cur[0]):
                    reused = guess
        if reused:
            self.inc_reused += 1
        else:
            self.inc_rebuilt += 1

        gid = self._inc_gid
        ev_cache = self._inc_ev
        encode_rel = self.vocab.relation.encode
        encode_attr = self.vocab.attr.encode
        tail = n - reused
        t_rel = np.empty(tail, dtype=np.int64)
        t_attr = np.empty(tail, dtype=np.int64)
        t_mask = np.empty(tail, dtype=np.int64)
        t_src = np.empty(tail, dtype=np.int64)
        t_dst = np.empty(tail, dtype=np.int64)
        t_ts = np.empty(tail, dtype=np.float64)
        for k in range(tail):
            e = ctx[reused + k]
            key = id(e)
            rec = ev_cache.get(key)
            if rec is None:
                g = gid.get(e.src)
                if g is None:
                    g = len(gid)
                    gid[e.src] = g
                h = gid.get(e.dst)
                if h is None:
                    h = len(gid)
                    gid[e.dst] = h
                rec = (encode_rel(e.rel), encode_attr(e.attr),
                       stable_mask_group(e, B_g), g, h, e.timestamp)
                ev_cache[key] = rec + (e,)  # hold a ref: id reuse
            t_rel[k], t_attr[k], t_mask[k] = rec[0], rec[1], rec[2]
            t_src[k], t_dst[k], t_ts[k] = rec[3], rec[4], rec[5]

        if reused:
            src_gid = np.concatenate([prev["src_gid"][-reused:], t_src])
            dst_gid = np.concatenate([prev["dst_gid"][-reused:], t_dst])
            rel_all = np.concatenate([prev["rel"][-reused:], t_rel])
            attr_all = np.concatenate([prev["attr"][-reused:], t_attr])
            maskg = np.concatenate([prev["maskg"][-reused:], t_mask])
            ts_epoch = np.concatenate([prev["ts_epoch"][-reused:], t_ts])
        else:
            src_gid, dst_gid = t_src, t_dst
            rel_all, attr_all = t_rel, t_attr
            maskg, ts_epoch = t_mask, t_ts

        g2l = np.full(len(gid), -1, dtype=np.int64)
        for name, position in idx.items():
            g = gid.get(name)
            if g is not None:
                g2l[g] = position
        pidx = g2l[src_gid]
        didx = g2l[dst_gid]
        # Only the events of the window just closed are "current"; everything
        # ahead of `start` is context-only, whether it was carried over or
        # rebuilt.
        grp_all = np.full(n, -1, dtype=np.int64)
        if start:
            grp_all[start:] = maskg[start:]
        else:
            grp_all[:] = maskg
        ts_all = (ts_epoch - t_ref).astype(np.float32)

        self._inc_ctx = ctx
        self._inc_arr = {
            "n": n, "src_gid": src_gid, "dst_gid": dst_gid,
            "rel": rel_all, "attr": attr_all, "maskg": maskg,
            "ts_epoch": ts_epoch,
        }
        return self._assemble_edges(pidx, didx, rel_all, attr_all, grp_all,
                                    ts_all, self.edge_aggregation,
                                    self.edge_count_aggregation)

    def _edge_arrays_full(
        self, win: Window, idx: dict[str, int], B_g: int, t_ref: float,
        ctx: list | None = None,
    ) -> dict:
        """Numpy directed-edge table for a window, built in one pass.

        Replaces the per-event Python loop that appended to seven lists for
        each of the two directed copies of every context event. Row order is
        unchanged: for each context event in order the (actor -> object) row
        then the (object -> actor) row, which the interleaved assignment below
        reproduces exactly.

        Both directed copies pass the same endpoint-admissibility test
        (``src in idx and dst in idx``), so one mask filters both.
        """
        ev = win.ctx_events if ctx is None else ctx
        n = len(ev)
        empty_i = np.empty(0, dtype=np.int64)
        if n == 0:
            return {
                "focal": empty_i, "counter": empty_i, "direction": empty_i,
                "rel": empty_i, "attr": empty_i, "group": empty_i,
                "ts": np.empty(0, dtype=np.float32),
                "count": empty_i,
            }
        if self._ev_meta_B_g != B_g:
            self._ev_meta.clear()
            self._ev_meta_B_g = B_g
        if len(self._ev_meta) > self._ev_meta_max:
            self._ev_meta.clear()

        memo = self._ev_meta
        get_idx = idx.get
        meta_get = memo.get
        encode_rel = self.vocab.relation.encode
        encode_attr = self.vocab.attr.encode
        cur_ids = {id(e) for e in win.cur_events}

        rel_all = np.empty(n, dtype=np.int64)
        attr_all = np.empty(n, dtype=np.int64)
        grp_all = np.empty(n, dtype=np.int64)
        pidx = np.empty(n, dtype=np.int64)
        didx = np.empty(n, dtype=np.int64)
        ts_all = np.empty(n, dtype=np.float32)
        for i, e in enumerate(ev):
            key = id(e)
            meta = meta_get(key)
            if meta is None:
                meta = (encode_rel(e.rel), encode_attr(e.attr),
                        stable_mask_group(e, B_g))
                memo[key] = meta + (e,)   # hold a ref: id reuse
            rel_all[i] = meta[0]
            attr_all[i] = meta[1]
            grp_all[i] = meta[2] if key in cur_ids else -1
            pidx[i] = get_idx(e.src, -1)
            didx[i] = get_idx(e.dst, -1)
            ts_all[i] = e.timestamp - t_ref

        keep = (pidx >= 0) & (didx >= 0)
        if not keep.all():
            pidx, didx = pidx[keep], didx[keep]
            rel_all, attr_all = rel_all[keep], attr_all[keep]
            grp_all, ts_all = grp_all[keep], ts_all[keep]
        return self._assemble_edges(pidx, didx, rel_all, attr_all, grp_all,
                                    ts_all, self.edge_aggregation,
                                    self.edge_count_aggregation)

    def _raw_edge_rows(
        self,
        win: Window,
        idx: dict[str, int],
        B_g: int,
        unmasked: bool,
    ) -> dict:
        """Build the per-window directed-edge table once (shared by masks).

        Rows are the two directed versions of every context event whose
        endpoints are in ``idx``, with precomputed vocab ids, the float32
        timestamp, and the stable mask group. Each mask view derives its
        filtered edge set and per-node age/omega from this table, so the
        per-event loop (vocab lookup, float conversion, endpoint checks) runs
        once per window instead of once per mask view.
        """
        key = (id(win), B_g, bool(unmasked))
        rows = None if _NO_ID_CACHE else self._raw_edge_cache.get(key)
        if rows is not None:
            return rows
        if not _NO_ID_CACHE:
            self._raw_edge_cache.clear()
        # Timestamps are absolute seconds since the epoch (~1.5e9). Casting
        # them to float32 directly quantises them to a 128-s grid, so the
        # graph branch's only temporal channel (E_age and omega) would have a
        # coarser resolution than the 15-s detection window and could not tell
        # two consecutive windows apart. Only differences of these values are
        # ever used (node_max_ts - ts), so a per-window origin is free.
        t_ref = float(win.t_start) if self.time_origin == "window" else 0.0
        arr = self._edge_arrays(win, idx, B_g, t_ref)
        # Index -> name, for the string columns the signature path consumes.
        names = [None] * len(idx)
        for name, position in idx.items():
            names[position] = name
        focal_idx = arr["focal"].tolist()
        counter_idx = arr["counter"].tolist()
        rows = {
            "focal": [names[i] for i in focal_idx],
            "counter": [names[i] for i in counter_idx],
            "focal_idx": focal_idx,
            "counter_idx": counter_idx,
            "direction": arr["direction"].tolist(),
            "rel": arr["rel"].tolist(),
            "attr": arr["attr"].tolist(),
            "ts": arr["ts"].tolist(),
            "group": arr["group"].tolist(),
        }
        rows["_win"] = win                # hold a ref: id reuse
        self._raw_edge_cache[key] = rows
        return rows

    def _node_edge_descriptors(
        self,
        win: Window,
        mask_b: int,
        nodes: list[str],
        idx: dict[str, int],
        B_g: int,
        unmasked: bool,
    ) -> dict[str, list[tuple[str, tuple]]]:
        """Per-node incident edge descriptors for one mask view.

        Returns {node: [(counter_node, eta), ...]} where eta is the exact
        canonical edge descriptor used by layer signatures. The per-window
        edge table is built once (``_raw_edge_rows``); per mask view the
        filter, per-focal max timestamp, and age/omega arithmetic (float32
        rounding) replicate ``_edge_tensors`` exactly, so signature equality
        still implies identical computation inputs.
        """
        rows = self._raw_edge_rows(win, idx, B_g, unmasked)
        by_node: dict[str, list[tuple[str, tuple]]] = {
            node: [] for node in nodes
        }
        keep_mask = np.asarray(rows["group"]) != mask_b
        if unmasked:
            keep_mask[:] = True
        keep = np.nonzero(keep_mask)[0]
        if keep.size == 0:
            return by_node
        f = np.asarray(rows["focal_idx"], dtype=np.int64)[keep]
        c = np.asarray(rows["counter_idx"], dtype=np.int64)[keep]
        d = np.asarray(rows["direction"], dtype=np.int64)[keep]
        r = np.asarray(rows["rel"], dtype=np.int64)[keep]
        a = np.asarray(rows["attr"], dtype=np.int64)[keep]
        ts = np.asarray(rows["ts"], dtype=np.float32)[keep]
        node_max_ts = np.zeros(len(nodes), dtype=np.float32)
        np.maximum.at(node_max_ts, f, ts)
        age = (node_max_ts[f] - ts).astype(np.float32)
        omega = np.exp(-self.gamma * age.astype(np.float64)).astype(np.float32)
        age_bits = age.astype(np.float64).view(np.int64)
        omega_bits = omega.astype(np.float64).view(np.int64)
        focal_l, counter_l = rows["focal"], rows["counter"]
        for pos in range(len(f)):
            i = int(keep[pos])
            by_node[focal_l[i]].append((
                counter_l[i],
                (int(d[pos]), int(r[pos]), int(a[pos]),
                 int(age_bits[pos]), int(omega_bits[pos])),
            ))
        return by_node

    def _layer_signatures(
        self,
        ell: int,
        nodes: list[str],
        prev_sigs: dict[str, tuple],
        edge_items: dict[str, list[tuple[str, tuple]]],
        cfg_id: str,
        recursive: bool,
    ) -> dict[str, tuple]:
        """sigma^{(ell)} for every node.

        Layerwise policy includes the neighbor layer-(ell-1) signatures
        (recursive dependency closure). The one-hop heuristic drops them.
        """
        sigs: dict[str, tuple] = {}
        for node in nodes:
            items = edge_items.get(node, [])
            if recursive:
                terms = sorted(
                    (eta, prev_sigs[counter]) for counter, eta in items
                )
            else:
                terms = sorted(eta for _, eta in items)
            sigs[node] = layer_signature(
                cfg_id, ell, prev_sigs[node], terms
            )
        return sigs

    def forward(
        self,
        win: Window,
        mask_b: int,
        node_seqs,
        seq_model,
        tau0,
        target_nodes: set[str],
        B_g: int,
        cache: LayerwiseCache | None = None,
        cfg_id: str = "",
        window_idx: int = 0,
        sequence_limit: int = 0,
        max_batch_events: int = 0,
        unmasked: bool = False,
    ) -> tuple[torch.Tensor, dict[str, int], dict[str, str]]:
        """Full masked forward for view b. Returns node reps and node index."""
        self._B_g = B_g
        with PROF("graph.collect_nodes"):
            nodes, idx, etype = self._collect_nodes(win)
        dev = self.h0_proj.weight.device
        PROF.count("graph.nodes", len(nodes))
        PROF.count("graph.ctx_events", len(win.ctx_events))

        # Layer 0 with optional exact per-node cache.
        if cache is not None and cfg_id:
            t_sig = time.perf_counter()
            layer0_sigs = self._layer0_signatures(
                nodes, etype, node_seqs, mask_b, B_g, target_nodes, cfg_id,
                sequence_limit=sequence_limit,
                unmasked=unmasked,
            )
            cache.add_signature_time(time.perf_counter() - t_sig)
            hit_rows: dict[str, torch.Tensor] = {}
            missing: list[str] = []
            for n in nodes:
                row = cache.lookup(0, mask_b, n, layer0_sigs[n])
                if row is None:
                    missing.append(n)
                else:
                    hit_rows[n] = row
        else:
            layer0_sigs = {}
            hit_rows = {}
            missing = nodes

        if missing:
            with PROF("graph.layer0"):
                H0_missing, _, _, _ = self.encode_layer0(
                    win, mask_b, node_seqs, seq_model, tau0,
                    target_nodes, B_g, nodes=missing, idx=idx, etype=etype,
                    sequence_limit=sequence_limit,
                    max_batch_events=max_batch_events,
                    unmasked=unmasked,
                )
            PROF.count("graph.layer0_nodes", len(missing))
            if cache is not None and cfg_id:
                for position, node in enumerate(missing):
                    cache.put(
                        0, mask_b, node, layer0_sigs[node],
                        H0_missing[position], window_idx,
                    )
        else:
            H0_missing = None

        if cache is not None and cfg_id:
            missing_index = {n: i for i, n in enumerate(missing)}
            H0 = torch.empty(
                (len(nodes), self.hidden), dtype=torch.float32, device=dev
            )
            for position, node in enumerate(nodes):
                if node in hit_rows:
                    H0[position] = hit_rows[node].to(dev)
                else:
                    H0[position] = H0_missing[missing_index[node]]
        else:
            H0 = H0_missing

        with PROF("graph.edges"):
            (focal, counter, direction, rel, attr, ts,
             edge_count) = self._edge_tensors(
                win, mask_b, idx, B_g, unmasked=unmasked)
        PROF.count("graph.edge_rows", focal.numel())
        if focal.numel():
            node_max_ts = scatter(
                ts, focal, dim=0, dim_size=len(nodes), reduce="max"
            )
            age = (node_max_ts[focal] - ts).clamp(min=0.0)
            omega = torch.exp(-self.gamma * age)
        else:
            age = torch.empty_like(ts)
            omega = torch.empty_like(ts)

        # Layerwise dependency-aware gating for every message-passing layer.
        # A node's layer-l signature covers its own layer-(l-1) signature, its
        # incident edges (direction, relation, attr, exact age/omega), and --
        # under the proposed policy -- the layer-(l-1) signatures of all
        # neighbors. Missing nodes are recomputed with a partial scatter that
        # preserves per-node reduction order, so cached and fresh outputs are
        # numerically identical when signatures match.
        H = H0
        prev_sigs = layer0_sigs if (cache is not None and cfg_id) else None
        edge_items = None
        if cache is not None and cfg_id:
            t_sig = time.perf_counter()
            edge_items = self._node_edge_descriptors(
                win, mask_b, nodes, idx, B_g, unmasked
            )
            cache.add_signature_time(time.perf_counter() - t_sig)
        recursive = (
            getattr(cache, "policy", "layerwise") == "layerwise"
            if cache is not None
            else True
        )
        layer0_only = (
            getattr(cache, "policy", "layerwise") == "layer0"
            if cache is not None
            else False
        )
        _mp_t0 = PROF.start()
        # Relation/attribute/age embeddings depend only on the edge table, not
        # on the layer, so with the layerwise cache disabled (the default) they
        # are built once here instead of once per layer inside _layer_update.
        hoisted_emb = (
            self._edge_embeddings(rel, attr, age)
            if cache is None and focal.numel() else None
        )
        for ell in range(self.layers):
            if cache is not None and cfg_id and not layer0_only:
                layer_key = ell + 1   # L0 = input, L1..L = message passing
                t_sig = time.perf_counter()
                ell_sigs = self._layer_signatures(
                    ell, nodes, prev_sigs, edge_items, cfg_id,
                    recursive=recursive,
                )
                cache.add_signature_time(time.perf_counter() - t_sig)
                hit_rows: dict[str, torch.Tensor] = {}
                missing: list[str] = []
                for n in nodes:
                    row = cache.lookup(layer_key, mask_b, n, ell_sigs[n])
                    if row is None:
                        missing.append(n)
                    else:
                        hit_rows[n] = row
            else:
                ell_sigs = {}
                hit_rows = {}
                missing = nodes

            if cache is not None and cfg_id and not layer0_only:
                if missing:
                    if len(missing) == len(nodes):
                        H_missing = self._layer_update(
                            ell, H, focal, counter, direction, rel, attr,
                            age, omega, len(nodes),
                            edge_emb=hoisted_emb,
                        )
                    else:
                        missing_t = torch.tensor(
                            [idx[n] for n in missing],
                            dtype=torch.long, device=dev,
                        )
                        edge_keep = torch.isin(focal, missing_t)
                        local_focal = torch.searchsorted(
                            missing_t, focal[edge_keep]
                        )
                        H_missing = self._layer_update(
                            ell, H,
                            focal[edge_keep], counter[edge_keep],
                            direction[edge_keep], rel[edge_keep],
                            attr[edge_keep], age[edge_keep],
                            omega[edge_keep], len(nodes),
                            local_focal=local_focal,
                            missing_full_idx=missing_t,
                        )
                else:
                    H_missing = None

                missing_index = {n: i for i, n in enumerate(missing)}
                H_next = torch.empty(
                    (len(nodes), self.hidden),
                    dtype=torch.float32, device=dev,
                )
                for position, node in enumerate(nodes):
                    if node in hit_rows:
                        H_next[position] = hit_rows[node].to(dev)
                    else:
                        H_next[position] = H_missing[
                            missing_index[node]
                        ]
                for position, node in enumerate(missing):
                    cache.put(
                        layer_key, mask_b, node, ell_sigs[node],
                        H_next[idx[node]], window_idx,
                    )
            else:
                H_missing = self._layer_update(
                    ell, H, focal, counter, direction, rel, attr,
                    age, omega, len(nodes),
                    edge_emb=hoisted_emb,
                    paired=self._paired_edges,
                    dir0=self._dir0,
                    count=edge_count,
                )
                H_next = H_missing
            H = H_next
            prev_sigs = ell_sigs

        PROF.add("graph.msg_pass", _mp_t0)
        return H, idx, etype

    def decode_masked(self, H, idx, etype, win, mask_b, B_g):
        """Decode attributes of masked events (K_g tasks) at focal endpoints."""
        dev = H.device
        # `stable_mask_group` formats a string and runs BLAKE2b, and the same
        # group is needed once per mask view (B_g times per window). The value
        # is already memoised per event by the edge-table builders, so read it
        # from there instead of rehashing; a miss still computes it, so the
        # result does not depend on call order.
        if self._ev_meta_B_g != B_g:
            self._ev_meta.clear()
            self._ev_meta_B_g = B_g
        if len(self._ev_meta) > self._ev_meta_max:
            self._ev_meta.clear()
        memo = self._ev_meta
        encode_type = self.vocab.entity_type.encode
        time_bucket = self.vocab.time_bucket
        eval_nodes = win.eval_nodes
        idx_get = idx.get
        t_end = win.t_end

        rows = []
        for e in win.cur_events:
            key = id(e)
            meta = memo.get(key)
            if meta is None:
                meta = (self.vocab.relation.encode(e.rel),
                        self.vocab.attr.encode(e.attr),
                        stable_mask_group(e, B_g))
                memo[key] = meta + (e,)   # hold a ref: id reuse
            if meta[2] != mask_b:
                continue
            age_bucket = time_bucket(max(0.0, t_end - e.timestamp))
            rel_id = meta[0]
            src_pos = idx_get(e.src)
            if src_pos is not None and e.src in eval_nodes:
                rows.append((
                    e.src, e, 1, e.dst, e.dst_type, src_pos,
                    encode_type(etype.get(e.src, "<UNK>")), age_bucket, rel_id,
                ))
            dst_pos = idx_get(e.dst)
            if dst_pos is not None and e.dst in eval_nodes:
                rows.append((
                    e.dst, e, 2, e.src, e.src_type, dst_pos,
                    encode_type(etype.get(e.dst, "<UNK>")), age_bucket, rel_id,
                ))

        if not rows:
            return []

        focal_idx = torch.tensor(
            [row[5] for row in rows], dtype=torch.long, device=dev
        )
        attr_ids = torch.tensor(
            [row[6] for row in rows], dtype=torch.long, device=dev
        )
        attr_emb = self.attr_embed(attr_ids)
        o = torch.cat([H[focal_idx], attr_emb], dim=-1)
        lp_rel = F.log_softmax(self.head_rel(o), -1)
        lp_role = F.log_softmax(self.head_role(o), -1)
        lp_ctr = F.log_softmax(self.head_ctr(o), -1)
        lp_time = F.log_softmax(self.head_time(o), -1)

        results = []
        for i, row in enumerate(rows):
            focal, event, role_id, counter, ctr_type = row[:5]
            results.append({
                "focal": focal, "event": event,
                "lp_rel": lp_rel[i], "lp_role": lp_role[i],
                "lp_ctr": lp_ctr[i], "lp_time": lp_time[i],
                "y_rel": row[8],
                    "y_role": role_id,
                    "y_ctr": self.vocab.entity_type.encode(ctr_type),
                    "y_time": row[7],
            })
        return results
