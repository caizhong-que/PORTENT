"""Causal Node-Centered Predictor (Section 4.2).

Uses GRU_seq over the ordered event views of a node. Position i is predicted
from the causal prefix c_{i-1} = q_{i-1}, so no current/future event enters its
own prediction. Heads: relation, counterpart type (categorical) and inter-event
time (regression, i>1 only).

Long sequences are processed as chunks with hidden state carried across chunk
boundaries. During training, hidden state is detached between chunks (TBPTT);
during inference, forward causality is exact.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..common.types import Event
from ..data.vocab import Vocab
from .event_encoder import EventEncoder, norm_delta


class CausalSeqPredictor(nn.Module):
    def __init__(self, vocab: Vocab, encoder: EventEncoder,
                 hidden: int, n_delta_buckets: int, dropout: float = 0.1):
        super().__init__()
        self.vocab = vocab
        self.encoder = encoder
        self.gru = nn.GRU(encoder.out_dim, hidden, batch_first=True)
        self.q_sos = nn.Parameter(torch.zeros(hidden))
        self.drop = nn.Dropout(dropout)
        self.head_rel = nn.Linear(hidden, len(vocab.relation))
        self.head_ctr = nn.Linear(hidden, len(vocab.entity_type))
        self.head_time = nn.Linear(hidden, 1)   # g_Delta
        self.hidden = hidden

    @staticmethod
    def _chunk_seqs(
        seqs_by_focal: dict[str, list[Event]],
        max_batch_events: int,
    ) -> list[dict[str, list[Event]]]:
        """Greedily pack nodes so that nodes * max_len <= max_batch_events."""
        items = sorted(
            seqs_by_focal.items(),
            key=lambda item: len(item[1]),
            reverse=True,
        )
        chunks: list[dict[str, list[Event]]] = []
        current: list[tuple[str, list[Event]]] = []
        current_max = 0
        for node, seq in items:
            length = len(seq)
            new_max = max(current_max, length)
            if current and (len(current) + 1) * new_max > max_batch_events:
                chunks.append(dict(current))
                current = []
                current_max = 0
            current.append((node, seq))
            current_max = max(current_max, length)
        if current:
            chunks.append(dict(current))
        return chunks

    def _build_inputs(self, seq: list[Event], focal: str, tau0: float):
        """Return (X [n,enc], targets) for a node's ordered event views."""
        xs, rel_t, ctr_t, dlt_t = [], [], [], []
        prev_ts = None
        for i, ev in enumerate(seq):
            delta = norm_delta(prev_ts, ev.timestamp, tau0)
            is_start = (i == 0)
            xs.append(self.encoder.encode_view(ev, focal, delta, is_start))
            role_src = (ev.src == focal)
            ctr_type = ev.dst_type if role_src else ev.src_type
            rel_t.append(self.vocab.relation.encode(ev.rel))
            ctr_t.append(self.vocab.entity_type.encode(ctr_type))
            dlt_t.append(delta)
            prev_ts = ev.timestamp
        X = torch.stack(xs, dim=0)  # [n, enc]
        return X, rel_t, ctr_t, dlt_t

    def forward_node(self, seq: list[Event], focal: str, tau0: float):
        """Return causal prefix states c_{i-1} for i=1..n and the final state."""
        X, rel_t, ctr_t, dlt_t = self._build_inputs(seq, focal, tau0)
        n = X.size(0)
        out, _ = self.gru(X.unsqueeze(0))
        out = out.squeeze(0)
        prefixes = torch.cat([self.q_sos.unsqueeze(0), out[:-1]], dim=0)
        prefixes = self.drop(prefixes)
        logp_rel = F.log_softmax(self.head_rel(prefixes), dim=-1)
        logp_ctr = F.log_softmax(self.head_ctr(prefixes), dim=-1)
        delta_hat = self.head_time(prefixes).squeeze(-1)
        return {
            "logp_rel": logp_rel, "logp_ctr": logp_ctr,
            "delta_hat": delta_hat,
            "rel_t": torch.tensor(rel_t, device=X.device),
            "ctr_t": torch.tensor(ctr_t, device=X.device),
            "delta_t": torch.tensor(dlt_t, device=X.device),
            "final_state": out[-1] if n > 0 else self.q_sos,
            "n": n,
        }

    def _build_chunk_inputs(
        self,
        seqs_by_focal: dict[str, list[Event]],
        tau0: float,
        prev_ts_by_node: dict[str, float],
        is_first_chunk: bool,
    ):
        """Encode one chunk of node sequences with cross-chunk deltas."""
        seqs_by_focal = dict(
            sorted(
                seqs_by_focal.items(),
                key=lambda item: len(item[1]),
                reverse=True,
            )
        )
        node_ids = [node for node, seq in seqs_by_focal.items() if seq]
        if not node_ids:
            return None
        max_len = max(len(seqs_by_focal[n]) for n in node_ids)
        specs: list[tuple[Event, str, float, bool]] = []
        lengths: list[int] = []
        rel_targets: list[list[int]] = []
        ctr_targets: list[list[int]] = []
        delta_targets: list[list[float]] = []

        for node in node_ids:
            seq = seqs_by_focal[node]
            lengths.append(len(seq))
            rel_row: list[int] = []
            ctr_row: list[int] = []
            delta_row: list[float] = []
            prev_ts = prev_ts_by_node.get(node)
            for i, ev in enumerate(seq):
                delta = norm_delta(prev_ts, ev.timestamp, tau0)
                specs.append(
                    (ev, node, delta, is_first_chunk and i == 0)
                )
                role_src = ev.src == node
                rel_row.append(self.vocab.relation.encode(ev.rel))
                ctr_row.append(
                    self.vocab.entity_type.encode(
                        ev.dst_type if role_src else ev.src_type
                    )
                )
                delta_row.append(delta)
                prev_ts = ev.timestamp
            rel_targets.append(rel_row)
            ctr_targets.append(ctr_row)
            delta_targets.append(delta_row)

        encoded = self.encoder.encode_views(specs)
        flat_indices: list[int] = []
        for i, length in enumerate(lengths):
            base = i * max_len
            flat_indices.extend(range(base, base + length))
        flat_tensor = torch.tensor(
            flat_indices, dtype=torch.long, device=encoded.device
        )
        X = torch.zeros(
            (len(node_ids) * max_len, self.encoder.out_dim),
            dtype=encoded.dtype,
            device=encoded.device,
        )
        X[flat_tensor] = encoded
        X = X.view(len(node_ids), max_len, self.encoder.out_dim)

        lengths_t = torch.tensor(lengths, dtype=torch.long, device=X.device)
        pos = torch.arange(max_len, device=X.device).unsqueeze(0)
        valid = pos < lengths_t.unsqueeze(1)
        # Build target tensors with one flat write per field instead of one
        # torch.tensor per node per field (thousands of tiny tensor calls).
        rel_flat = [x for row in rel_targets for x in row]
        ctr_flat = [x for row in ctr_targets for x in row]
        delta_flat = [x for row in delta_targets for x in row]
        rel_t = torch.full(
            (len(node_ids) * max_len,), -100, dtype=torch.long, device=X.device
        )
        ctr_t = torch.full(
            (len(node_ids) * max_len,), -100, dtype=torch.long, device=X.device
        )
        delta_t = torch.zeros(
            (len(node_ids) * max_len,), dtype=X.dtype, device=X.device
        )
        rel_t[flat_tensor] = torch.tensor(
            rel_flat, dtype=torch.long, device=X.device
        )
        ctr_t[flat_tensor] = torch.tensor(
            ctr_flat, dtype=torch.long, device=X.device
        )
        delta_t[flat_tensor] = torch.tensor(
            delta_flat, dtype=X.dtype, device=X.device
        )
        rel_t = rel_t.view(len(node_ids), max_len)
        ctr_t = ctr_t.view(len(node_ids), max_len)
        delta_t = delta_t.view(len(node_ids), max_len)

        return {
            "node_ids": node_ids,
            "X": X,
            "lengths": lengths_t,
            "valid": valid,
            "rel_t": rel_t,
            "ctr_t": ctr_t,
            "delta_t": delta_t,
        }

    def _run_gru(
        self,
        batch: dict,
        init_hidden: torch.Tensor,
        prefix_init: torch.Tensor,
    ) -> dict:
        X = batch["X"]
        lengths = batch["lengths"]
        packed = torch.nn.utils.rnn.pack_padded_sequence(
            X, lengths.cpu(), batch_first=True, enforce_sorted=True
        )
        out, _ = self.gru(packed, init_hidden.unsqueeze(0))
        out, _ = torch.nn.utils.rnn.pad_packed_sequence(
            out, batch_first=True, total_length=X.size(1)
        )
        batch_size = out.size(0)
        prefixes = torch.cat(
            [prefix_init.unsqueeze(1), out[:, :-1]], dim=1
        )
        prefixes = self.drop(prefixes)
        last = (
            torch.arange(batch_size, device=out.device),
            (lengths - 1).clamp(min=0),
        )
        return {
            "node_ids": batch["node_ids"],
            "logp_rel": F.log_softmax(self.head_rel(prefixes), dim=-1),
            "logp_ctr": F.log_softmax(self.head_ctr(prefixes), dim=-1),
            "delta_hat": self.head_time(prefixes).squeeze(-1),
            "lengths": lengths,
            "valid": batch["valid"],
            "rel_t": batch["rel_t"],
            "ctr_t": batch["ctr_t"],
            "delta_t": batch["delta_t"],
            "final_states": out[last],
        }

    def _forward_unlimited(
        self,
        seqs_by_focal: dict[str, list[Event]],
        tau0: float,
    ) -> dict:
        batch = self._build_chunk_inputs(seqs_by_focal, tau0, {}, True)
        if batch is None:
            return {}
        batch_size = len(batch["node_ids"])
        zeros = torch.zeros(
            (batch_size, self.hidden),
            dtype=batch["X"].dtype,
            device=batch["X"].device,
        )
        prefix = self.q_sos.to(batch["X"].device).expand(batch_size, -1)
        return self._run_gru(batch, zeros, prefix)

    def _iter_stateful(
        self,
        seqs_by_focal: dict[str, list[Event]],
        tau0: float,
        chunk_size: int,
        max_batch_events: int,
    ):
        """Yield ``(result, chunk_idx, chunk_size)`` per stateful chunk group.

        Long sequences are processed as chunks with hidden state carried
        across chunk boundaries (detached during training, TBPTT). This is
        the single chunk engine: ``forward_batch`` merges its results into
        full-length buffers, while streaming consumers (loss, scoring,
        final states) consume them directly. The per-position values are
        identical in both paths.
        """
        # Inference carries the hidden state exactly across chunk boundaries,
        # so longer eval chunks only cut per-chunk launch/Python overhead
        # (identical math). Training keeps the configured TBPTT chunk size.
        if not self.training and chunk_size > 0:
            chunk_size = max(chunk_size, 1024)
        chunks: dict[str, list[list[Event]]] = {}
        for node, seq in seqs_by_focal.items():
            if not seq:
                continue
            chunks[node] = [
                seq[i:i + chunk_size]
                for i in range(0, len(seq), chunk_size)
            ]
        full_node_ids = list(chunks.keys())
        if not full_node_ids:
            return
        dev = self.head_rel.weight.device
        hidden: dict[str, torch.Tensor | None] = {
            n: None for n in full_node_ids
        }
        prev_ts_by_node: dict[str, float] = {}
        max_chunks = max(len(chunks[n]) for n in full_node_ids)

        for c in range(max_chunks):
            chunk_seqs = {
                n: chunks[n][c]
                for n in full_node_ids
                if c < len(chunks[n])
            }
            for group in self._chunk_seqs(chunk_seqs, max_batch_events):
                batch = self._build_chunk_inputs(
                    group, tau0, prev_ts_by_node, c == 0
                )
                if batch is None:
                    continue
                batch_size = len(batch["node_ids"])
                init = torch.stack(
                    [
                        (
                            hidden[n]
                            if hidden[n] is not None
                            else torch.zeros(
                                self.hidden,
                                dtype=batch["X"].dtype,
                                device=dev,
                            )
                        )
                        for n in batch["node_ids"]
                    ]
                )
                prefix = (
                    self.q_sos.to(dev).expand(batch_size, -1)
                    if c == 0
                    else init
                )
                result = self._run_gru(batch, init, prefix)
                for row, node in enumerate(result["node_ids"]):
                    final = result["final_states"][row]
                    if self.training:
                        final = final.detach()
                    hidden[node] = final
                    prev_ts_by_node[node] = group[node][-1].timestamp
                yield result, c, chunk_size

    def _forward_stateful(
        self,
        seqs_by_focal: dict[str, list[Event]],
        tau0: float,
        chunk_size: int,
        max_batch_events: int,
    ) -> dict:
        """Process long sequences as stateful chunks with hidden carry."""
        chunks: dict[str, list[list[Event]]] = {}
        for node, seq in seqs_by_focal.items():
            if not seq:
                continue
            chunks[node] = [
                seq[i:i + chunk_size]
                for i in range(0, len(seq), chunk_size)
            ]
        full_node_ids = list(chunks.keys())
        if not full_node_ids:
            return {}

        max_full_len = max(
            len(seqs_by_focal[n]) for n in full_node_ids
        )
        n_total = len(full_node_ids)
        dev = self.head_rel.weight.device
        n_rel = len(self.vocab.relation)
        n_ctr = len(self.vocab.entity_type)
        node_to_row = {n: i for i, n in enumerate(full_node_ids)}

        logp_rel = torch.zeros((n_total, max_full_len, n_rel), device=dev)
        logp_ctr = torch.zeros((n_total, max_full_len, n_ctr), device=dev)
        delta_hat = torch.zeros((n_total, max_full_len), device=dev)
        lengths = torch.tensor(
            [len(seqs_by_focal[n]) for n in full_node_ids],
            dtype=torch.long,
            device=dev,
        )
        valid_full = torch.zeros(
            (n_total, max_full_len), dtype=torch.bool, device=dev
        )
        rel_t = torch.full(
            (n_total, max_full_len), -100, dtype=torch.long, device=dev
        )
        ctr_t = torch.full(
            (n_total, max_full_len), -100, dtype=torch.long, device=dev
        )
        delta_t = torch.zeros(
            (n_total, max_full_len), dtype=torch.float32, device=dev
        )
        final_states = torch.zeros((n_total, self.hidden), device=dev)

        for result, c, eff_chunk_size in self._iter_stateful(
            seqs_by_focal, tau0, chunk_size, max_batch_events
        ):
            flat_valid: list[int] = []
            chunk_offset = c * eff_chunk_size
            for row, node in enumerate(result["node_ids"]):
                full_row = node_to_row[node]
                length = int(result["lengths"][row])
                base = full_row * max_full_len + chunk_offset
                flat_valid.extend(range(base, base + length))
            flat_tensor = torch.tensor(
                flat_valid, dtype=torch.long, device=dev
            )
            chunk_valid = result["valid"]
            logp_rel.view(-1, n_rel)[flat_tensor] = (
                result["logp_rel"][chunk_valid].to(logp_rel.dtype)
            )
            logp_ctr.view(-1, n_ctr)[flat_tensor] = (
                result["logp_ctr"][chunk_valid].to(logp_ctr.dtype)
            )
            delta_hat.view(-1)[flat_tensor] = (
                result["delta_hat"][chunk_valid].to(delta_hat.dtype)
            )
            rel_t.view(-1)[flat_tensor] = result["rel_t"][chunk_valid]
            ctr_t.view(-1)[flat_tensor] = result["ctr_t"][chunk_valid]
            delta_t.view(-1)[flat_tensor] = (
                result["delta_t"][chunk_valid].to(delta_t.dtype)
            )
            valid_full.view(-1)[flat_tensor] = True

            final_rows: list[int] = []
            final_vals: list[torch.Tensor] = []
            for row, node in enumerate(result["node_ids"]):
                final = result["final_states"][row]
                if self.training:
                    final = final.detach()
                final_rows.append(node_to_row[node])
                final_vals.append(final)
            if final_rows:
                final_states[torch.tensor(
                    final_rows, dtype=torch.long, device=dev
                )] = torch.stack(final_vals).to(final_states.dtype)

        return {
            "node_ids": full_node_ids,
            "logp_rel": logp_rel,
            "logp_ctr": logp_ctr,
            "delta_hat": delta_hat,
            "lengths": lengths,
            "valid": valid_full,
            "rel_t": rel_t,
            "ctr_t": ctr_t,
            "delta_t": delta_t,
            "final_states": final_states,
        }

    def forward_batch(
        self,
        seqs_by_focal: dict[str, list[Event]],
        tau0: float,
        max_batch_events: int = 0,
        sequence_limit: int = 0,
    ) -> dict:
        """Batch GRU forward; sequence_limit is a chunk size, not a cap."""
        seqs_by_focal = {
            node: seq for node, seq in seqs_by_focal.items() if seq
        }
        if not seqs_by_focal:
            return {}

        if (
            sequence_limit > 0
            and any(len(seq) > sequence_limit for seq in seqs_by_focal.values())
        ):
            return self._forward_stateful(
                seqs_by_focal, tau0, sequence_limit, max_batch_events
            )

        if max_batch_events <= 0:
            return self._forward_unlimited(seqs_by_focal, tau0)

        chunks = self._chunk_seqs(seqs_by_focal, max_batch_events)
        if len(chunks) == 1:
            return self._forward_unlimited(chunks[0], tau0)

        full_node_ids: list[str] = []
        full_lengths: dict[str, int] = {}
        for chunk in chunks:
            for node, seq in chunk.items():
                if node not in full_lengths:
                    full_node_ids.append(node)
                    full_lengths[node] = len(seq)

        n_total = len(full_node_ids)
        max_full_len = max(full_lengths.values(), default=0)
        dev = self.head_rel.weight.device
        n_rel = len(self.vocab.relation)
        n_ctr = len(self.vocab.entity_type)
        node_to_row = {node: i for i, node in enumerate(full_node_ids)}

        logp_rel = torch.zeros((n_total, max_full_len, n_rel), device=dev)
        logp_ctr = torch.zeros((n_total, max_full_len, n_ctr), device=dev)
        delta_hat = torch.zeros((n_total, max_full_len), device=dev)
        lengths = torch.zeros(n_total, dtype=torch.long, device=dev)
        valid_full = torch.zeros(
            (n_total, max_full_len), dtype=torch.bool, device=dev
        )
        rel_t = torch.full(
            (n_total, max_full_len), -100, dtype=torch.long, device=dev
        )
        ctr_t = torch.full(
            (n_total, max_full_len), -100, dtype=torch.long, device=dev
        )
        delta_t = torch.zeros(
            (n_total, max_full_len), dtype=torch.float32, device=dev
        )
        final_states = torch.zeros((n_total, self.hidden), device=dev)
        rel_parts: list[torch.Tensor] = []
        ctr_parts: list[torch.Tensor] = []
        delta_parts: list[torch.Tensor] = []
        rel_t_parts: list[torch.Tensor] = []
        ctr_t_parts: list[torch.Tensor] = []
        delta_t_parts: list[torch.Tensor] = []
        final_parts: list[torch.Tensor] = []
        final_rows: list[int] = []
        flat_valid: list[int] = []

        for chunk in chunks:
            result = self._forward_unlimited(chunk, tau0)
            chunk_valid = result["valid"]
            rel_parts.append(result["logp_rel"][chunk_valid])
            ctr_parts.append(result["logp_ctr"][chunk_valid])
            delta_parts.append(result["delta_hat"][chunk_valid])
            rel_t_parts.append(result["rel_t"][chunk_valid])
            ctr_t_parts.append(result["ctr_t"][chunk_valid])
            delta_t_parts.append(result["delta_t"][chunk_valid])
            for row, node in enumerate(result["node_ids"]):
                full_row = node_to_row[node]
                length = int(result["lengths"][row])
                lengths[full_row] = length
                base = full_row * max_full_len
                flat_valid.extend(range(base, base + length))
                final_parts.append(result["final_states"][row])
                final_rows.append(full_row)

        valid_flat_tensor = torch.tensor(
            flat_valid, dtype=torch.long, device=dev
        )
        valid_full.view(-1)[valid_flat_tensor] = True
        logp_rel.view(-1, n_rel)[valid_flat_tensor] = torch.cat(
            rel_parts
        ).to(logp_rel.dtype)
        logp_ctr.view(-1, n_ctr)[valid_flat_tensor] = torch.cat(
            ctr_parts
        ).to(logp_ctr.dtype)
        delta_hat.view(-1)[valid_flat_tensor] = torch.cat(
            delta_parts
        ).to(delta_hat.dtype)
        rel_t.view(-1)[valid_flat_tensor] = torch.cat(rel_t_parts)
        ctr_t.view(-1)[valid_flat_tensor] = torch.cat(ctr_t_parts)
        delta_t.view(-1)[valid_flat_tensor] = torch.cat(
            delta_t_parts
        ).to(delta_t.dtype)
        final_states[torch.tensor(
            final_rows, dtype=torch.long, device=dev
        )] = torch.stack(final_parts).to(final_states.dtype)

        return {
            "node_ids": full_node_ids,
            "logp_rel": logp_rel,
            "logp_ctr": logp_ctr,
            "delta_hat": delta_hat,
            "lengths": lengths,
            "valid": valid_full,
            "rel_t": rel_t,
            "ctr_t": ctr_t,
            "delta_t": delta_t,
            "final_states": final_states,
        }

    def iter_batches(
        self,
        seqs_by_focal: dict[str, list[Event]],
        tau0: float,
        max_batch_events: int = 0,
        sequence_limit: int = 0,
    ):
        """Streaming batches: yield ``(result, is_first_chunk, stateful)``.

        ``result`` is a per-batch dict from ``_run_gru`` (logp_rel/logp_ctr/
        delta_hat/rel_t/ctr_t/delta_t/lengths/valid/final_states). Unlike
        ``forward_batch``, nothing is ever materialized at the full window
        length, so memory is bounded by the largest chunk batch instead of
        ``n_nodes x max_seq_len x vocab``. Every per-position value is
        bit-identical to ``forward_batch``.
        """
        seqs_by_focal = {
            node: seq for node, seq in seqs_by_focal.items() if seq
        }
        if not seqs_by_focal:
            return
        if (
            sequence_limit > 0
            and any(len(seq) > sequence_limit for seq in seqs_by_focal.values())
        ):
            for result, c, _ in self._iter_stateful(
                seqs_by_focal, tau0, sequence_limit, max_batch_events
            ):
                yield result, (c == 0), True
            return
        if max_batch_events <= 0:
            yield self._forward_unlimited(seqs_by_focal, tau0), True, False
            return
        for chunk in self._chunk_seqs(seqs_by_focal, max_batch_events):
            yield self._forward_unlimited(chunk, tau0), True, False

    def seq_final_states(
        self,
        seqs_by_focal: dict[str, list[Event]],
        tau0: float,
        max_batch_events: int = 0,
        sequence_limit: int = 0,
    ) -> dict[str, torch.Tensor]:
        """Batch final GRU states used by graph layer-0 features."""
        finals: dict[str, torch.Tensor] = {}
        for result, _, stateful in self.iter_batches(
            seqs_by_focal, tau0,
            max_batch_events=max_batch_events,
            sequence_limit=sequence_limit,
        ):
            for i, node in enumerate(result["node_ids"]):
                final = result["final_states"][i]
                if self.training and stateful:
                    final = final.detach()
                finals[node] = final
        return finals

    def seq_final_state(self, seq: list[Event], focal: str, tau0: float):
        """s_{t,v}: final sequential state used as graph layer-0 input."""
        if not seq:
            return self.q_sos.detach()
        X, *_ = self._build_inputs(seq, focal, tau0)
        out, _ = self.gru(X.unsqueeze(0))
        return out.squeeze(0)[-1]

    def loss(
        self,
        batch_nodes,
        tau0,
        lam_rel,
        lam_ctr,
        lam_time,
        kappa,
        max_batch_events: int = 0,
        sequence_limit: int = 0,
    ):
        """L_seq over a batch of (seq, focal) node views."""
        seqs_by_focal = {
            focal: seq for seq, focal in batch_nodes if seq
        }
        dev = self.head_rel.weight.device
        rel_sum = torch.tensor(0.0, device=dev)
        ctr_sum = torch.tensor(0.0, device=dev)
        time_sum = torch.tensor(0.0, device=dev)
        n_cat = 0
        n_time = 0
        for result, is_first, _ in self.iter_batches(
            seqs_by_focal, tau0,
            max_batch_events=max_batch_events,
            sequence_limit=sequence_limit,
        ):
            valid = result["valid"]
            n_cat += int(valid.sum())
            rel_sum = rel_sum + F.nll_loss(
                result["logp_rel"][valid],
                result["rel_t"][valid],
                reduction="sum",
            )
            ctr_sum = ctr_sum + F.nll_loss(
                result["logp_ctr"][valid],
                result["ctr_t"][valid],
                reduction="sum",
            )
            if is_first:
                positions = torch.arange(
                    result["logp_rel"].size(1), device=result["logp_rel"].device
                ).unsqueeze(0)
                time_mask = valid & (positions >= 1)
            else:
                time_mask = valid
            n_time += int(time_mask.sum())
            if int(time_mask.sum()):
                time_sum = time_sum + F.huber_loss(
                    result["delta_hat"][time_mask],
                    result["delta_t"][time_mask],
                    delta=kappa,
                    reduction="sum",
                )
        total = 0.0
        if n_cat:
            total = total + (lam_rel * rel_sum + lam_ctr * ctr_sum) / n_cat
        if n_time:
            total = total + lam_time * time_sum / n_time
        if isinstance(total, torch.Tensor):
            return total
        return torch.tensor(total, device=dev)
