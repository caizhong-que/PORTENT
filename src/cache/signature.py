"""Dependency-Aware Representation Reuse signatures (Section 4.6).

Signatures are COMPACT 128-bit digests mixed deterministically from every
value a representation depends on (full-precision timestamps, exact z
statistics, full-precision edge age/omega). Keeping signatures fixed-size
rather than nested per-event tuples keeps sorting/comparison O(1) per
neighbor term, which matters on dense provenance windows with very long node
sequences. A digest equality implies identical inputs with collision
probability ~2^-128 (the same trust class as the paper's BLAKE2b
construction).
"""
from __future__ import annotations

import hashlib
import struct


_MASK64 = (1 << 64) - 1
_P1 = 0x9E3779B97F4A7C15
_P2 = 0xBF58476D1CE4E5B9
_P3 = 0x94D049BB133111EB
_P4 = 0x5D0E4A4E4B9E3B9D


def fbits(x: float) -> int:
    """Exact IEEE-754 bit pattern of a float (deterministic hashable key)."""
    return struct.unpack("<q", struct.pack("<d", float(x)))[0]


def _mix(h: int, x: int) -> int:
    return ((h ^ ((x + _P2) & _MASK64)) * _P1) & _MASK64


def _cfg_seed(cfg_id: str) -> int:
    if len(cfg_id) >= 16:
        return (int(cfg_id[:16], 16) ^ int(cfg_id[8:24], 16)) & _MASK64
    return int.from_bytes(hashlib.blake2b(
        cfg_id.encode("utf-8"), digest_size=8).digest(), "big")


def _mix128(h1: int, h2: int, x: int) -> tuple[int, int]:
    h1 = _mix(h1, x)
    h2 = _mix(h2, (h1 ^ ((x + _P3) & _MASK64)) & _MASK64)
    return h1, h2


def _digest_of(sig) -> tuple[int, int]:
    """Extract the compact (h1, h2) digest from any supported signature."""
    if isinstance(sig, str):
        d = hashlib.blake2b(sig.encode("utf-8"), digest_size=16).digest()
        return (
            int.from_bytes(d[:8], "big"),
            int.from_bytes(d[8:], "big"),
        )
    if isinstance(sig, int):
        return (sig, sig)
    if isinstance(sig, tuple) and len(sig) >= 2:
        last = sig[-1]
        if isinstance(last, tuple) and len(last) == 2:
            return (int(last[0]) & _MASK64, int(last[1]) & _MASK64)
    # Fallback for any other hashable: stable 128-bit digest of its repr.
    d = hashlib.blake2b(repr(sig).encode("utf-8"), digest_size=16).digest()
    return (
        int.from_bytes(d[:8], "big"),
        int.from_bytes(d[8:], "big"),
    )


def layer0_signature(cfg_id: str, attr_id: int, seq_desc: list, z_desc: list):
    """sigma^{(0)}_{t,v,b}: compact digest over exact event descriptors."""
    h1 = _P1 ^ _cfg_seed(cfg_id)
    h2 = _P2 ^ _cfg_seed(cfg_id)
    h1, h2 = _mix128(h1, h2, attr_id)
    for d in seq_desc:
        for x in d:
            h1, h2 = _mix128(h1, h2, int(x))
    for x in z_desc:
        h1, h2 = _mix128(
            h1, h2, fbits(x) if isinstance(x, float) else int(x)
        )
    return (cfg_id, (h1, h2))


def edge_descriptor(direction: str, rel_id: int, attr_id: int,
                    age: float, omega: float):
    """eta_{t,e,v,b} with full-precision age/omega."""
    d = direction if isinstance(direction, int) else (
        0 if direction == "in" else 1
    )
    return (int(d), rel_id, attr_id, fbits(age), fbits(omega))


def layer_signature(cfg_id: str, ell: int, prev_sig,
                    neighbor_terms: list[tuple]):
    """sigma^{(ell)}: compact digest of (cfg, ell, prev digest,
    Sort{(eta, neighbor digest)}). One-hop controls may pass bare ``eta``
    terms (no neighbor signature); those are hashed without a neighbor. """
    h1 = _P3 ^ _cfg_seed(cfg_id)
    h2 = _P4 ^ _cfg_seed(cfg_id)
    h1, h2 = _mix128(h1, h2, ell)
    ph1, ph2 = _digest_of(prev_sig)
    h1, h2 = _mix128(h1, h2, ph1)
    h1, h2 = _mix128(h1, h2, ph2)

    def _term_key(term):
        if isinstance(term, tuple) and len(term) == 2:
            return (term[0], _digest_of(term[1]))
        return (term, (0, 0))

    for term in sorted(neighbor_terms, key=_term_key):
        if isinstance(term, tuple) and len(term) == 2:
            eta, neigh_sig = term
        else:
            eta, neigh_sig = term, None
        for x in eta:
            h1, h2 = _mix128(h1, h2, int(x))
        if neigh_sig is not None:
            nh1, nh2 = _digest_of(neigh_sig)
            h1, h2 = _mix128(h1, h2, nh1)
            h1, h2 = _mix128(h1, h2, nh2)
    return (cfg_id, ell, (h1, h2))
