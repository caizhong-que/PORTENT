"""Opt-in per-stage timing for the online scoring path.

The online-efficiency table reports one number per stream, which is not enough
to decide where the time goes - and in particular whether representation reuse
has anything to win. This module accumulates wall-clock seconds per named
stage with negligible overhead when disabled.

Usage:
    from ..common.prof import PROF
    with PROF("graph.msg_pass"):
        ...
    PROF.count("graph.nodes", n)

`PROF.enabled` is False until `run.py --profile-stages <path>` turns it on, and
the context manager still runs (it is a no-op) so instrumentation does not
change the code path being measured.
"""
from __future__ import annotations

import time
from contextlib import contextmanager
from collections import defaultdict


class Profiler:
    def __init__(self) -> None:
        self.enabled = False
        self.seconds: dict[str, float] = defaultdict(float)
        self.calls: dict[str, int] = defaultdict(int)
        self.counters: dict[str, float] = defaultdict(float)

    @contextmanager
    def stage(self, name: str):
        if not self.enabled:
            yield
            return
        t0 = time.perf_counter()
        try:
            yield
        finally:
            self.seconds[name] += time.perf_counter() - t0
            self.calls[name] += 1

    def __call__(self, name: str):
        return self.stage(name)

    def count(self, name: str, value: float) -> None:
        if self.enabled:
            self.counters[name] += float(value)

    def start(self) -> float | None:
        """Timestamp for manual (non-context-manager) spans."""
        return time.perf_counter() if self.enabled else None

    def add(self, name: str, t0: float | None) -> None:
        if self.enabled and t0 is not None:
            self.seconds[name] += time.perf_counter() - t0
            self.calls[name] += 1

    def reset(self) -> None:
        self.seconds.clear()
        self.calls.clear()
        self.counters.clear()

    def report(self) -> dict:
        total = sum(self.seconds.values())
        return {
            "total_seconds": total,
            "stages": {
                k: {
                    "seconds": round(v, 4),
                    "calls": self.calls[k],
                    "share": round(v / total, 4) if total else 0.0,
                }
                for k, v in sorted(
                    self.seconds.items(), key=lambda kv: -kv[1]
                )
            },
            "counters": {k: round(v, 2) for k, v in self.counters.items()},
        }


PROF = Profiler()
