"""NodeType baseline (RQ1 / Table 3).

The baseline trains a benign node-type classifier: given a node's causal
event-view prefix, it predicts the node's *semantic type*. At evaluation,
the anomaly score is the calibrated surprisal of the observed type,
``-log p(type | prefix)``. Malicious entities usually retain their correct
semantic types, so this score should be a weak anomaly signal -- that is the
argument the paper makes against node-type classification uncertainty.

The classifier uses the same shared event encoder, the same evaluated
node--window instances, and the same benign-only calibration protocol as
FLASH-RT, so RQ1 compares the behavioral objective against the node-type
objective under identical conditions.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..common.types import Event
from ..data.vocab import Vocab
from .event_encoder import EventEncoder, norm_delta
from .causal_seq import CausalSeqPredictor


class NodeTypeClassifier(nn.Module):
    """Causal node-type classifier with a shared event encoder."""

    def __init__(self, vocab: Vocab, encoder: EventEncoder,
                 hidden: int, dropout: float = 0.1):
        super().__init__()
        self.vocab = vocab
        self.encoder = encoder
        self.gru = nn.GRU(encoder.out_dim, hidden, batch_first=True)
        self.q_sos = nn.Parameter(torch.zeros(hidden))
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden, len(vocab.entity_type))
        self.hidden = hidden

    def _build_inputs(
        self,
        seqs_by_focal: dict[str, list[Event]],
        tau0: float,
    ):
        """Encode all event views and the per-event focal-type targets."""
        node_ids = [node for node, seq in seqs_by_focal.items() if seq]
        if not node_ids:
            return None
        specs: list[tuple[Event, str, float, bool]] = []
        lengths: list[int] = []
        type_rows: list[list[int]] = []
        for node in node_ids:
            seq = seqs_by_focal[node]
            lengths.append(len(seq))
            row: list[int] = []
            prev_ts = None
            for i, ev in enumerate(seq):
                delta = norm_delta(prev_ts, ev.timestamp, tau0)
                specs.append((ev, node, delta, i == 0))
                role_src = ev.src == node
                focal_type = ev.src_type if role_src else ev.dst_type
                row.append(self.vocab.entity_type.encode(focal_type))
                prev_ts = ev.timestamp
            type_rows.append(row)

        encoded = self.encoder.encode_views(specs)
        max_len = max(lengths)
        X = torch.zeros(
            (len(node_ids), max_len, self.encoder.out_dim),
            dtype=encoded.dtype,
            device=encoded.device,
        )
        flat_indices: list[int] = []
        for i, length in enumerate(lengths):
            base = i * max_len
            flat_indices.extend(range(base, base + length))
        flat = torch.tensor(
            flat_indices, dtype=torch.long, device=encoded.device
        )
        X.view(-1, self.encoder.out_dim)[flat] = encoded

        lengths_t = torch.tensor(lengths, dtype=torch.long, device=X.device)
        pos = torch.arange(max_len, device=X.device).unsqueeze(0)
        valid = pos < lengths_t.unsqueeze(1)
        type_flat = [x for row in type_rows for x in row]
        type_t = torch.full(
            (len(node_ids), max_len), -100, dtype=torch.long, device=X.device
        )
        type_t.view(-1)[flat] = torch.tensor(
            type_flat, dtype=torch.long, device=X.device
        )
        return {
            "node_ids": node_ids,
            "X": X,
            "lengths": lengths_t,
            "valid": valid,
            "type_t": type_t,
        }

    def forward_batch(
        self,
        seqs_by_focal: dict[str, list[Event]],
        tau0: float,
    ) -> dict:
        """Return per-event log p(focal type | causal prefix) and final states."""
        batch = self._build_inputs(seqs_by_focal, tau0)
        if batch is None:
            return {}
        X, lengths = batch["X"], batch["lengths"]
        # cuDNN GRU rejects unsorted packed batches; sort by length
        # descending, pack with enforce_sorted, then restore row order.
        X = X.contiguous()
        lengths_t = lengths.to(X.device)
        lengths_sorted, order = torch.sort(lengths_t, descending=True)
        inv = torch.empty_like(order)
        inv[order] = torch.arange(order.numel(), device=order.device)
        Xs = X[order].contiguous()
        packed = torch.nn.utils.rnn.pack_padded_sequence(
            Xs, lengths_sorted.cpu(), batch_first=True, enforce_sorted=True
        )
        batch_size = X.size(0)
        init = torch.zeros(
            (1, batch_size, self.hidden),
            dtype=X.dtype,
            device=X.device,
        )
        try:
            with torch.backends.cudnn.flags(enabled=True,
                                            deterministic=False):
                out, _ = self.gru(packed, init)
        except RuntimeError as exc:
            if "CUDNN" not in str(exc).upper():
                raise
            # cuDNN GRU rejects some (batch, seqlen) shapes on this
            # workload; fall back to the native implementation.
            with torch.backends.cudnn.flags(enabled=False):
                out, _ = self.gru(packed, init)
        out, _ = torch.nn.utils.rnn.pad_packed_sequence(
            out, batch_first=True, total_length=X.size(1)
        )
        out = out[inv].contiguous()
        # ``out`` has been restored to the original input order above.  Keep
        # node identifiers in that same order; reordering them again pairs a
        # node with another node's sequence length after length-sorted packing.
        node_ids = list(batch["node_ids"])
        prefix_init = self.q_sos.to(X.device).unsqueeze(0).expand(
            batch_size, -1
        )
        prefixes = torch.cat([prefix_init.unsqueeze(1), out[:, :-1]], dim=1)
        logp = F.log_softmax(self.head(self.drop(prefixes)), dim=-1)
        last = (
            torch.arange(batch_size, device=X.device),
            (lengths - 1).clamp(min=0),
        )
        return {
            "node_ids": node_ids,
            "logp": logp,
            "lengths": lengths,
            "valid": batch["valid"],
            "type_t": batch["type_t"],
            "final_states": out[last],
        }

    def seq_final_states(
        self,
        seqs_by_focal: dict[str, list[Event]],
        tau0: float,
        max_batch_events: int = 0,
    ) -> dict[str, torch.Tensor]:
        """Final GRU states, used when the classifier feeds graph features."""
        finals: dict[str, torch.Tensor] = {}
        for result, _ in self.iter_batches(seqs_by_focal, tau0,
                                           max_batch_events):
            for i, node in enumerate(result["node_ids"]):
                finals[node] = result["final_states"][i]
        return finals

    def iter_batches(
        self,
        seqs_by_focal: dict[str, list[Event]],
        tau0: float,
        max_batch_events: int = 0,
    ):
        """Streaming node batches, yielding ``(result, True)`` per group.

        Node groups are packed so ``nodes * max_len <= max_batch_events``,
        keeping the padded encoder tensor bounded for dense windows.
        """
        seqs_by_focal = {
            node: seq for node, seq in seqs_by_focal.items() if seq
        }
        if not seqs_by_focal:
            return
        if max_batch_events <= 0:
            yield self.forward_batch(seqs_by_focal, tau0), True
            return
        chunks = CausalSeqPredictor._chunk_seqs(seqs_by_focal, max_batch_events)
        for chunk in chunks:
            yield self.forward_batch(chunk, tau0), True

    def loss(
        self,
        batch_nodes,
        tau0,
        max_batch_events: int = 0,
    ):
        """Cross-entropy over observed focal types (benign training only)."""
        seqs_by_focal = {
            focal: seq for seq, focal in batch_nodes if seq
        }
        total = torch.tensor(0.0, device=self.head.weight.device)
        n = 0
        for result, _ in self.iter_batches(seqs_by_focal, tau0,
                                           max_batch_events):
            valid = result["valid"]
            total = total + F.nll_loss(
                result["logp"][valid],
                result["type_t"][valid],
                reduction="sum",
            )
            n += int(valid.sum())
        if n:
            return total / n
        return torch.tensor(0.0, device=self.head.weight.device)
