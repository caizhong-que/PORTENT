"""Context selection policies must stay usable by the graph branch.

The one hard requirement is that no event of the window just closed is ever
sampled away: those are the masked targets, so dropping one silently removes a
prediction the score depends on. The rest is about the policy actually doing
what it claims - keeping the horizon while lowering density.
"""
from __future__ import annotations

import pytest

from src.common.types import Event
from src.data.windows import Windowizer

L_W, L_G = 15.0, 3600.0
PER_WINDOW = 300


def _stream(n_windows: int = 260):
    t0 = 1_500_000_000.0
    order = 0
    for w in range(n_windows):
        for k in range(PER_WINDOW):
            yield Event(
                src=f"P{k % 11}", rel="READ", dst=f"F{k % 7}",
                timestamp=t0 + w * L_W + k * (L_W / PER_WINDOW), attr="",
                src_type="PROCESS", dst_type="FILE", host="h",
                obj_path="", order=order)
            order += 1


def _last_window(policy: str, cap: int, **kw):
    """Last window of one shared event list.

    `_stream` is a generator function: calling it twice builds *different*
    Event objects, which would make every identity comparison below vacuous.
    """
    wz = Windowizer(L_W, L_G, 512, max_context_events=cap,
                    context_policy=policy, **kw)
    wins = list(wz.process(iter(EVENTS)))
    return wins[-1]


EVENTS: list[Event] = []


def setup_module(module) -> None:
    global EVENTS
    EVENTS = list(_stream())


@pytest.mark.parametrize("policy,kw", [
    ("recent", {}),
    ("uniform", {}),
    ("tiered", {"tier_recent_seconds": 300.0}),
])
def test_current_window_events_survive_every_policy(policy, kw):
    win = _last_window(policy, 4000, **kw)
    ctx = {id(e) for e in win.ctx_events}
    missing = [e for e in win.cur_events if id(e) not in ctx]
    assert not missing, f"{policy} dropped {len(missing)} current-window events"
    assert len(win.ctx_events) <= 4000
    ts = [e.timestamp for e in win.ctx_events]
    assert ts == sorted(ts), "context must stay in timestamp order"


def test_sampling_widens_the_horizon_at_the_same_budget():
    # The budget has to exceed the recent tier, otherwise `tiered` correctly
    # degrades to `recent` (it cannot keep events it has no room for) and the
    # comparison is vacuous. 300 s at 20 events/s is 6,000 events, so 12,000
    # leaves room for the older part.
    cap = 12000
    recent = _last_window("recent", cap)
    uniform = _last_window("uniform", cap)
    tiered = _last_window("tiered", cap, tier_recent_seconds=300.0)

    def span(win):
        ts = [e.timestamp for e in win.ctx_events]
        return (max(ts) - min(ts)) / 60.0

    assert span(recent) < 12.0, "recent should be a short, dense window"
    assert span(uniform) > 30.0, "uniform should cover most of the hour"
    assert span(tiered) > 45.0, "tiered should keep the whole horizon"
    for win in (recent, uniform, tiered):
        assert len(win.ctx_events) <= cap


def test_tiered_keeps_the_recent_seconds_whole():
    """Every tier event that survived L_g eviction must still be present."""
    win = _last_window("tiered", 12000, tier_recent_seconds=300.0)
    full = _last_window("recent", 0)          # uncapped: the true horizon
    # Same boundary the implementation uses: the tier runs from the window end.
    tier = [e for e in full.ctx_events if e.timestamp >= win.t_end - 300.0]
    assert 5000 < len(tier) <= 6100, f"unexpected tier size {len(tier)}"
    kept = {id(e) for e in win.ctx_events}
    missing = [e for e in tier if id(e) not in kept]
    assert not missing, f"tiered dropped {len(missing)} events inside the tier"
    # ...and the older part is sampled down, not kept whole
    assert len(win.ctx_events) - len(tier) < len(full.ctx_events) - len(tier)


def test_recent_matches_the_shipped_behaviour():
    """`recent` must be exactly the old `ctx[-cap:]` slice."""
    cap = 4000
    wz = Windowizer(L_W, L_G, 512, max_context_events=0)
    full = list(wz.process(_stream()))[-1].ctx_events
    win = _last_window("recent", cap)
    assert win.ctx_events == full[-cap:]
