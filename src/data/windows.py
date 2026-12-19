"""Chronological, non-overlapping detection windows with L_g context graphs.

Section 5.2: the stream is divided into non-overlapping windows of duration
L_w. For each completed window we build a context graph over the preceding L_g
time units. Memory is bounded by evicting events older than L_g and dropping
window state beyond `max_live_windows`.

Only nodes participating in current-window events are evaluated. Historical
nodes provide context but are not scored (no extra negatives).
"""
from __future__ import annotations

import bisect
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Iterator

from ..common.types import Event


def _timestamp(event: Event) -> float:
    """bisect key: `ctx` is in stream order, so its timestamps are sorted."""
    return event.timestamp


@dataclass
class Window:
    idx: int
    t_start: float
    t_end: float
    cur_events: list[Event] = field(default_factory=list)   # E_t^cur
    ctx_events: list[Event] = field(default_factory=list)   # G_t (>= L_g back)
    eval_nodes: set[str] = field(default_factory=set)       # V_t^eval
    # Raw current-window events are kept separately when ingestion-time
    # aggregation is enabled.  They preserve activity/throughput statistics;
    # graph and sequence branches use the aggregated `cur_events`.
    raw_cur_events: list[Event] = field(default_factory=list)
    raw_cur_n: int = 0
    agg_cur_n: int = 0
    aggregated: bool = False

    def hosts(self) -> set[str]:
        return {e.host for e in self.cur_events}


class Windowizer:
    """Streaming windowizer. Feed timestamp-ordered events; get completed windows."""

    def __init__(
        self,
        L_w: float,
        L_g: float,
        max_live_windows: int = 512,
        max_context_events: int = 0,
        context_policy: str = "recent",
        tier_recent_seconds: float = 300.0,
        aggregate_events: bool = False,
        max_unique_events: int = 20000,
    ):
        self.L_w = float(L_w)
        self.L_g = float(L_g)
        self.max_live = max_live_windows
        self.max_context_events = max_context_events
        # How the context is chosen when more events are in range than the
        # cap allows:
        #   "recent"  - keep the newest `max_context_events` (shipped
        #               behaviour: on a dense stream the cap silently decides
        #               the horizon, which is why CLEARSCOPE's "1 hour" is
        #               really 3.5 minutes);
        #   "uniform" - deterministic stride sample across the whole L_g
        #               span, so the horizon stays L_g but at lower density;
        #   "tiered"  - keep everything inside `tier_recent_seconds` and
        #               stride-sample the older part, giving recent events
        #               full temporal resolution at the same row budget as
        #               "uniform".
        if context_policy not in ("recent", "uniform", "tiered"):
            raise ValueError(f"unknown context policy {context_policy!r}")
        self.context_policy = context_policy
        self.tier_recent_seconds = float(tier_recent_seconds)
        self.aggregate_events = bool(aggregate_events)
        self.max_unique_events = int(max_unique_events or 0)
        self._ctx: deque[Event] = deque()
        self._cur: list[Event] = []
        self._win_idx = -1
        self._win_start: float | None = None

    def _flush_ctx(self, frontier: float) -> None:
        cutoff = frontier - self.L_g
        while self._ctx and self._ctx[0].timestamp < cutoff:
            self._ctx.popleft()

    def process(self, events: Iterator[Event]) -> Iterator[Window]:
        for ev in events:
            if self._win_start is None:
                self._win_start = ev.timestamp
                self._win_idx = 0
            while ev.timestamp >= self._win_start + self.L_w:
                yield from self._complete_window()
                self._win_start += self.L_w
                self._win_idx += 1
            self._cur.append(ev)
            self._ctx.append(ev)
        yield from self._complete_window()

    def _complete_window(self) -> Iterator[Window]:
        if not self._cur:
            return
        t_end = self._win_start + self.L_w
        self._flush_ctx(t_end)
        ctx_events = list(self._ctx)
        if self.max_context_events and len(ctx_events) > self.max_context_events:
            ctx_events = self._select_context(ctx_events, t_end)
        eval_nodes: set[str] = set()
        for e in self._cur:
            eval_nodes.add(e.src)
            eval_nodes.add(e.dst)
        eval_nodes.discard("<NULL>")
        raw_cur = self._cur
        raw_n = len(raw_cur)
        cur_events = raw_cur
        aggregated = False
        if self.aggregate_events and raw_n:
            cur_events, aggregated = aggregate_window_events(
                raw_cur, self.max_unique_events)
        win = Window(
            idx=self._win_idx,
            t_start=self._win_start,
            t_end=t_end,
            cur_events=cur_events,
            ctx_events=ctx_events,
            eval_nodes=eval_nodes,
            raw_cur_events=raw_cur if aggregated else [],
            raw_cur_n=raw_n,
            agg_cur_n=len(cur_events),
            aggregated=aggregated,
        )
        self._cur = []
        yield win
    def _select_context(self, ctx: list[Event], t_end: float) -> list[Event]:
        """Reduce an over-budget context to `max_context_events`.

        Every policy keeps the events of the window just closed intact - they
        are the masked targets, so dropping one would silently remove a
        prediction the score depends on - and samples by a fixed stride rather
        than randomly, so a run is reproducible.
        """
        cap = self.max_context_events
        if self.context_policy == "recent":
            return ctx[-cap:]
        key = _timestamp
        tail_start = bisect.bisect_left(ctx, t_end - self.L_w, key=key)
        tail, older = ctx[tail_start:], ctx[:tail_start]
        room = cap - len(tail)
        if room <= 0 or not older:
            return ctx[-cap:]
        if self.context_policy == "tiered":
            # Everything inside the recent tier is kept whole; the budget that
            # is left goes to a stride sample of the older part.
            split = bisect.bisect_left(older, t_end - self.tier_recent_seconds,
                                       key=key)
            keep, far = older[split:], older[:split]
            if len(keep) >= room:
                return keep[-room:] + tail
            room -= len(keep)
        else:
            keep, far = [], older
        stride = max(1, len(far) // room)
        sampled = far[::stride]
        if len(sampled) > room:
            sampled = sampled[-room:]
        return sampled + keep + tail


def node_incident_sequences(win: Window) -> dict[str, list[Event]]:
    """S_{t,v}: current-window event views incident to each eval node,
    ordered by (timestamp, audit-stream order) per Section 4.2."""
    seqs: dict[str, list[Event]] = defaultdict(list)
    for e in win.cur_events:
        if e.src in win.eval_nodes:
            seqs[e.src].append(e)
        if e.dst in win.eval_nodes and e.dst != e.src:
            seqs[e.dst].append(e)
    for v in seqs:
        seqs[v].sort(key=lambda x: (x.timestamp, x.order))
    return seqs


def node_incident_sequences_recent(
    win: Window, k: int
) -> dict[str, list[Event]]:
    """S_{t,v} extended over the context horizon: the node's most recent `k`
    incident events *inside G_t*, in causal order.

    `node_incident_sequences` only walks `win.cur_events`, which makes the
    sequence branch a 15-second model while the graph branch sees `L_g`. On the
    released CADETS ranges this matters: 99.9% of positive node-windows have
    prior events inside the hour (median 3,092) against 59% of negatives
    (median 1), while the current-window sequence is 53 events for positives
    and 2 for negatives.

    `win.ctx_events` is in stream (timestamp) order, so the tail of each list is
    already the recent end. Only evaluated nodes are collected, matching the
    current-window version.
    """
    seqs: dict[str, list[Event]] = defaultdict(list)
    eval_nodes = win.eval_nodes
    for e in win.ctx_events:
        if e.src in eval_nodes:
            seqs[e.src].append(e)
        if e.dst in eval_nodes and e.dst != e.src:
            seqs[e.dst].append(e)
    if k and k > 0:
        seqs = {v: events[-k:] for v, events in seqs.items()}
    return dict(seqs)


def aggregate_window_events(
    events: list[Event], max_unique: int = 20000
) -> tuple[list[Event], bool]:
    """Collapse repeated current-window events before any per-event work.

    Events are grouped by (src, rel, dst, attr). The representative event
    keeps the first timestamp and entity/type metadata; the raw event count is
    retained on the Window for activity and throughput. If the number of
    unique groups still exceeds `max_unique`, a deterministic temporal stride
    keeps a bounded subset.
    """
    if not events:
        return events, False
    groups: dict[tuple, Event] = {}
    for e in events:
        key = (e.src, e.rel, e.dst, e.attr)
        if key not in groups:
            groups[key] = e
    unique = list(groups.values())
    if max_unique and len(unique) > max_unique:
        stride = max(1, len(unique) // max_unique)
        unique = unique[::stride][:max_unique]
    return unique, True
