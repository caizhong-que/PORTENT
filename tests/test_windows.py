from __future__ import annotations

from src.common.types import Event
from src.data.windows import Windowizer, node_incident_sequences


def test_windowizer_groups_and_sorts_sequences():
    events = [
        Event(src="A", rel="R1", dst="B", timestamp=10.0, attr="",
              src_type="PROCESS", dst_type="FILE", host="h1", order=2),
        Event(src="A", rel="R2", dst="B", timestamp=10.0, attr="",
              src_type="PROCESS", dst_type="FILE", host="h1", order=1),
        Event(src="A", rel="R3", dst="B", timestamp=80.0, attr="",
              src_type="PROCESS", dst_type="FILE", host="h1", order=3),
    ]
    wins = list(Windowizer(60.0, 3600.0).process(iter(events)))
    assert len(wins) == 2
    seqs = node_incident_sequences(wins[0])
    assert [e.rel for e in seqs["A"]] == ["R2", "R1"]
    assert wins[0].eval_nodes == {"A", "B"}


def test_context_is_bounded_by_l_g():
    events = [
        Event(src="A", rel="OLD", dst="B", timestamp=0.0, attr="",
              src_type="PROCESS", dst_type="FILE", host="h1", order=1),
        Event(src="A", rel="NEW", dst="B", timestamp=3700.0, attr="",
              src_type="PROCESS", dst_type="FILE", host="h1", order=2),
    ]
    wins = list(Windowizer(60.0, 3600.0).process(iter(events)))
    assert len(wins) == 2
    assert [e.rel for e in wins[-1].ctx_events] == ["NEW"]
