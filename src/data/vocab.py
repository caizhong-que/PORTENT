"""Vocabularies built EXCLUSIVELY from benign training data (Section 5.2).

Any value not seen during benign training maps to a fixed <UNK> token id 1.
Token id 0 is reserved for <PAD>. This isolation is essential: OOV categories
observed only at test time must not silently enlarge the vocabulary.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Iterable

import numpy as np


def path_class_of(path: str, depth: int = 2) -> str:
    """Directory class of an object path: '/tmp/vUgefal' -> '/tmp/vUgefal'.

    Depth 2 keeps the top two components (matching the offline analysis that
    measured the rarity signal) while collapsing deep trees such as
    '/proc/182/stat' -> '/proc/182'. Empty or placeholder paths map to fixed
    tokens so the semantic channel is defined for every event.
    """
    p = str(path or "").strip()
    if not p:
        return "<nopath>"
    low = p.lower()
    if low in ("none", "null") or p.startswith("<"):
        return "<unknown>"
    parts = [x for x in p.split("/") if x]
    if not parts:
        return "<root>"
    return "/" + "/".join(parts[:depth])

PAD, UNK = "<PAD>", "<UNK>"


class Field:
    def __init__(self, name: str):
        self.name = name
        self.stoi: dict[str, int] = {PAD: 0, UNK: 1}
        self.frozen = False

    def add(self, token: str) -> None:
        if self.frozen:
            return
        if token not in self.stoi:
            self.stoi[token] = len(self.stoi)

    def encode(self, token: str) -> int:
        return self.stoi.get(token, 1)  # OOV -> <UNK>

    def freeze(self) -> None:
        self.frozen = True

    def __len__(self) -> int:
        return len(self.stoi)

    def to_dict(self) -> dict:
        return {"name": self.name, "stoi": self.stoi}

    @classmethod
    def from_dict(cls, d: dict) -> "Field":
        f = cls(d["name"])
        f.stoi = dict(d["stoi"])
        f.freeze()
        return f


@dataclass
class Vocab:
    relation: Field = field(default_factory=lambda: Field("relation"))
    entity_type: Field = field(default_factory=lambda: Field("entity_type"))
    attr: Field = field(default_factory=lambda: Field("attr"))
    # Semantic channel: directory class of the *object* path
    # (`predicateObjectPath`), which the stock 8-column export discards. Kept
    # as its own embedding channel so the encoder sees "/tmp" vs "/var/log"
    # rather than a post-hoc aggregate feature.
    path_class: Field = field(default_factory=lambda: Field("path_class"))
    # Temporal-distance bucket boundaries for the graph "time" task and delta.
    time_bucket_edges: list[float] = field(default_factory=list)
    delta_bucket_edges: list[float] = field(default_factory=list)
    # Benign type/relation frequencies (endpoint-level), used by the
    # model-free rarity components (rar_ctr / rar_rel). Built ONLY from
    # benign training windows, so rarity is label-free.
    type_counts: dict[str, int] = field(default_factory=dict)
    rel_counts: dict[str, int] = field(default_factory=dict)
    type_freq: dict[str, float] = field(default_factory=dict)
    rel_freq: dict[str, float] = field(default_factory=dict)
    # Joint (relation, counterpart entity type) counts. The marginals above
    # answer "how rare is this relation" and "how rare is this kind of
    # endpoint" separately; context selection wants the pair, which is what
    # separates a routine read of a file from an unusual one.
    pair_counts: dict[str, int] = field(default_factory=dict)
    pair_freq: dict[str, float] = field(default_factory=dict)

    def build_from_events(self, events: Iterable) -> "Vocab":
        for ev in events:
            self.relation.add(ev.rel)
            self.entity_type.add(ev.src_type)
            self.entity_type.add(ev.dst_type)
            self.attr.add(ev.attr)
            self.path_class.add(path_class_of(getattr(ev, "obj_path", "")))
            self.type_counts[ev.src_type] = (
                self.type_counts.get(ev.src_type, 0) + 1)
            self.type_counts[ev.dst_type] = (
                self.type_counts.get(ev.dst_type, 0) + 1)
            self.rel_counts[ev.rel] = self.rel_counts.get(ev.rel, 0) + 1
            self.pair_counts[f"{ev.rel}|{ev.dst_type}"] = (
                self.pair_counts.get(f"{ev.rel}|{ev.dst_type}", 0) + 1)
        return self

    def finalize_freqs(self) -> None:
        n = sum(self.type_counts.values()) or 1
        self.type_freq = {t: c / n for t, c in self.type_counts.items()}
        nr = sum(self.rel_counts.values()) or 1
        self.rel_freq = {r: c / nr for r, c in self.rel_counts.items()}
        np_ = sum(self.pair_counts.values()) or 1
        self.pair_freq = {k: c / np_ for k, c in self.pair_counts.items()}

    def fit_buckets(self, deltas: list[float], ages: list[float],
                    n_time: int, n_delta: int) -> None:
        """Estimate temporal-bucket boundaries from BENIGN data (Section 4.3)."""
        if deltas:
            qs = np.linspace(0, 1, n_delta + 1)[1:-1]
            self.delta_bucket_edges = np.quantile(deltas, qs).tolist()
        if ages:
            qs = np.linspace(0, 1, n_time + 1)[1:-1]
            self.time_bucket_edges = np.quantile(ages, qs).tolist()

    def time_bucket(self, age: float) -> int:
        return int(np.searchsorted(self.time_bucket_edges, age))

    def delta_bucket(self, delta: float) -> int:
        return int(np.searchsorted(self.delta_bucket_edges, delta))

    def freeze(self) -> None:
        self.relation.freeze()
        self.entity_type.freeze()
        self.attr.freeze()
        self.path_class.freeze()

    # ---- persistence -----------------------------------------------------
    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as fh:
            json.dump({
                "relation": self.relation.to_dict(),
                "entity_type": self.entity_type.to_dict(),
                "attr": self.attr.to_dict(),
                "path_class": self.path_class.to_dict(),
                "time_bucket_edges": self.time_bucket_edges,
                "delta_bucket_edges": self.delta_bucket_edges,
                "type_freq": self.type_freq,
                "rel_freq": self.rel_freq,
                "pair_freq": self.pair_freq,
            }, fh)

    @classmethod
    def load(cls, path: str) -> "Vocab":
        with open(path, "r", encoding="utf-8") as fh:
            d = json.load(fh)
        return cls(
            relation=Field.from_dict(d["relation"]),
            entity_type=Field.from_dict(d["entity_type"]),
            attr=Field.from_dict(d["attr"]),
            path_class=Field.from_dict(d["path_class"])
            if "path_class" in d else Field("path_class"),
            time_bucket_edges=list(d["time_bucket_edges"]),
            delta_bucket_edges=list(d["delta_bucket_edges"]),
            type_freq=dict(d.get("type_freq", {})),
            rel_freq=dict(d.get("rel_freq", {})),
            pair_freq=dict(d.get("pair_freq", {})),
        )
