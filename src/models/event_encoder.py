"""Shared event encoder (Section 5.4: seq and graph predictors share it).

Builds x_{t,v,i} = [E_r || E_rho || E_c(counterpart type) || E_a || E_delta ||
E_p(object path class) || e_start * b_start] from a node-centered event view.

``E_p`` is the semantic channel: the directory class of the *object* path
(``predicateObjectPath``). The stock 8-column export dropped that field, so
the model could not distinguish a payload dropped in ``/tmp`` from a benign
file in ``/var/log``; the channel restores it as a first-class token rather
than a post-hoc aggregate.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn

from ..common.types import Event
from ..data.vocab import Vocab, path_class_of


class EventEncoder(nn.Module):
    def __init__(self, vocab: Vocab, embed_dim: int, n_delta_buckets: int):
        super().__init__()
        d = embed_dim
        self.vocab = vocab
        self.E_r = nn.Embedding(len(vocab.relation), d, padding_idx=0)
        self.E_rho = nn.Embedding(3, d)          # {src, dst} + pad
        self.E_c = nn.Embedding(len(vocab.entity_type), d, padding_idx=0)
        self.E_a = nn.Embedding(len(vocab.attr), d, padding_idx=0)
        self.E_delta = nn.Embedding(n_delta_buckets + 1, d)
        self.E_p = nn.Embedding(len(vocab.path_class), d, padding_idx=0)
        self.e_start = nn.Parameter(torch.zeros(d))
        self.out_dim = 7 * d

    def encode_view(self, ev: Event, focal: str, delta: float,
                    is_start: bool) -> torch.Tensor:
        return self.encode_views([(ev, focal, delta, is_start)])[0]

    def encode_views(
        self,
        views: list[tuple[Event, str, float, bool]],
    ) -> torch.Tensor:
        """Batch event-view encoding with a single set of embedding lookups."""
        if not views:
            return torch.empty(
                (0, self.out_dim), device=self.E_r.weight.device
            )
        v = self.vocab
        dev = self.E_r.weight.device
        rel_ids: list[int] = []
        role_ids: list[int] = []
        ctr_ids: list[int] = []
        attr_ids: list[int] = []
        delta_ids: list[int] = []
        path_ids: list[int] = []
        start_flags: list[float] = []

        for ev, focal, delta, is_start in views:
            role = 1 if ev.src == focal else 2
            ctr_type = ev.dst_type if ev.src == focal else ev.src_type
            rel_ids.append(v.relation.encode(ev.rel))
            role_ids.append(role)
            ctr_ids.append(v.entity_type.encode(ctr_type))
            attr_ids.append(v.attr.encode(ev.attr))
            delta_ids.append(v.delta_bucket(delta))
            path_ids.append(v.path_class.encode(path_class_of(ev.obj_path)))
            start_flags.append(1.0 if is_start else 0.0)

        rel = torch.tensor(rel_ids, dtype=torch.long, device=dev)
        role = torch.tensor(role_ids, dtype=torch.long, device=dev)
        ctr = torch.tensor(ctr_ids, dtype=torch.long, device=dev)
        attr = torch.tensor(attr_ids, dtype=torch.long, device=dev)
        delta = torch.tensor(delta_ids, dtype=torch.long, device=dev)
        path = torch.tensor(path_ids, dtype=torch.long, device=dev)
        starts = torch.tensor(
            start_flags, dtype=torch.float32, device=dev
        ).unsqueeze(-1)

        return torch.cat(
            [
                self.E_r(rel),
                self.E_rho(role),
                self.E_c(ctr),
                self.E_a(attr),
                self.E_delta(delta),
                self.E_p(path),
                self.e_start * starts,
            ],
            dim=-1,
        )


def norm_delta(prev_ts: float | None, ts: float, tau0: float) -> float:
    """delta_{t,v,i} = log(1 + max(0, tau_i - tau_{i-1})/tau0). Zero for i=1."""
    if prev_ts is None:
        return 0.0
    return math.log1p(max(0.0, ts - prev_ts) / tau0)
