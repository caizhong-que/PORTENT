"""Semantic components: definitions, availability, and benign-reference math.

The definitions mirror `tools/analysis/windowed_increment_test.py`, which
measured the +0.033 increment for the current-window semantic block, so these
expectations are hand-computed from the same rules.
"""
from __future__ import annotations

from src.common.types import Event
from src.data.windows import Window
from src.models.semantic_state import (CumulativeSemantics, PathReference,
                                       build_reference, semantic_components,
                                       semantic_counts)


def _ev(src, rel, dst, obj_path="", attr="", ppid="", ret="", ts=1.0):
    return Event(src=src, rel=rel, dst=dst, timestamp=ts, attr=attr,
                 src_type="PROCESS", dst_type="FILE", host="h",
                 obj_path=obj_path, ppid=ppid, return_value=ret, order=0)


def _win(events):
    return Window(idx=0, t_start=0.0, t_end=15.0, cur_events=events,
                  ctx_events=list(events),
                  eval_nodes={e.src for e in events} |
                             {e.dst for e in events})


def test_reference_rarity_is_benign_frequency():
    benign = _win([
        _ev("P", "EVENT_READ", "F1", "/var/log/syslog"),
        _ev("P", "EVENT_READ", "F2", "/var/log/auth"),
        _ev("P", "EVENT_WRITE", "F3", "/tmp/drop", attr="bash"),
        _ev("P", "EVENT_WRITE", "F4", "/tmp/drop2", attr="bash"),
    ])
    ref = build_reference([benign])
    # '/var/log' seen twice, '/tmp/drop' once, out of 4 path events
    assert ref.total == 4
    assert ref.rarity("/var/log") == 1.0 - 2 / 4
    assert ref.rarity("/tmp/drop") == 1.0 - 1 / 4
    assert ref.rarity("/never/seen") == 1.0
    # Exec-image rarity normalises over the events that *have* an exec name,
    # not over the path events. The offline analysis
    # (tools/analysis/windowed_increment_test.py) divided both by
    # `total_events_with_path`, which mixes the two supports: exec names are
    # present on ~99.8% of events against 48.6% for object paths, so that
    # convention inflated every exec frequency roughly twofold and compressed
    # the exec-rarity range. Separate denominators are used here.
    assert ref.total_exec == 2
    assert ref.exec_rarity("bash") == 1.0 - 2 / 2
    assert ref.exec_rarity("nc") == 1.0


def test_reference_roundtrip():
    ref = PathReference()
    ref.observe(_ev("P", "EVENT_READ", "F", "/etc/passwd", attr="cat"))
    again = PathReference.from_dict(ref.to_dict())
    assert again.total == ref.total and again.total_exec == ref.total_exec
    assert again.rarity("/etc") == ref.rarity("/etc")
    assert again.exec_rarity("cat") == ref.exec_rarity("cat")


def test_components_hand_computed():
    benign = _win([_ev("B", "EVENT_READ", "F0", "/var/log/x", attr="ls")])
    ref = build_reference([benign])
    evs = [
        _ev("P1", "EVENT_CONNECT", "N1", "/tmp/payload", attr="bash",
            ppid="77", ret="-1"),
        _ev("P1", "EVENT_CONNECT", "N2", "/tmp/payload", attr="bash",
            ppid="77", ret="0"),
        _ev("P2", "EVENT_READ", "F1", "/etc/passwd", attr="cat", ppid="77"),
        _ev("P3", "EVENT_WRITE", "F2", "/dev/shm/out", attr="python"),
    ]
    out = semantic_components(_win(evs), ref)

    # P1: two events into /tmp/payload, both connect, both rarity 1.0
    p1 = out["P1"]
    assert p1["path_rarity_mean"] == 1.0 and p1["path_rarity_max"] == 1.0
    assert p1["net_remote"] == 2.0
    assert p1["failure_rate"] == 0.5          # one -1 out of two with a result
    assert p1["loader_hits"] == 0.0 and p1["cred_hits"] == 0.0

    # Objects receive the event's path signal too, but not the actor's ppid.
    assert out["N1"]["net_remote"] == 1.0
    assert out["N1"]["failure_rate"] is None

    # P2 touches a credential path; the object F1 sees the same path signal.
    assert out["P2"]["cred_hits"] == 1.0
    assert out["F1"]["cred_hits"] == 1.0

    # P3 writes into a staging directory.
    assert out["P3"]["staging_writes"] == 1.0
    assert out["P3"]["path_rarity_mean"] == 1.0

    # Family repetition: pid 77 covers P1 (CONNECT) and P2 (READ) -> two
    # relations over three events.
    assert abs(out["P1"]["family_repeat"] - (1.0 - 2 / 3)) < 1e-9
    assert out["P3"]["family_repeat"] is None   # no ppid on its events


def test_availability_is_none_not_zero():
    """An event without obj_path must not look like a perfectly common path."""
    ref = build_reference([_win([_ev("B", "EVENT_READ", "F", "/var/log/x")])])
    out = semantic_components(_win([_ev("P", "EVENT_READ", "F")]), ref)
    assert out["P"]["path_rarity_mean"] is None
    assert out["P"]["path_rarity_max"] is None
    assert out["P"]["loader_hits"] == 0.0       # a count is legitimately zero


def test_loader_and_staging_rules():
    ref = build_reference([_win([_ev("B", "EVENT_READ", "F", "/var/log/x")])])
    evs = [
        _ev("P", "EVENT_READ", "F1", "/etc/ld.so.preload"),
        _ev("P", "EVENT_READ", "F2", "/lib/libssl.so"),
        _ev("P", "EVENT_WRITE", "F3", "/var/tmp/stage"),
        _ev("P", "EVENT_READ", "F4", "/var/tmp/stage"),  # read, not a write
    ]
    out = semantic_components(_win(evs), ref)
    assert out["P"]["loader_hits"] == 2.0       # ld.so.preload + *.so
    assert out["P"]["staging_writes"] == 1.0    # only the WRITE counts


def test_semantic_counts_matches_components_support():
    """The counters behind the rates are the same ones the block reports."""
    evs = [
        _ev("P", "EVENT_READ", "F1", "/etc/ld.so.preload"),
        _ev("P", "EVENT_WRITE", "F2", "/tmp/stage"),
        _ev("P", "EVENT_CONNECT", "N1", "/var/log/x"),
    ]
    counts = semantic_counts(_win(evs))
    # P is the actor of all three; each object endpoint is also a node.
    assert counts["P"]["n_events"] == 3.0
    assert counts["P"]["loader_hits"] == 1.0
    assert counts["P"]["staging_writes"] == 1.0
    assert counts["P"]["net_events"] == 1.0


def test_cumulative_uses_strictly_earlier_windows():
    """Window 1 must see only window 0's counters, never its own."""
    w0 = _win([_ev("P", "EVENT_READ", "F1", "/etc/ld.so.preload")])
    w1 = _win([_ev("P", "EVENT_READ", "F2", "/etc/ld.so.preload"),
               _ev("P", "EVENT_WRITE", "F3", "/tmp/stage")])
    acc = CumulativeSemantics()

    first = acc.observe(w0)["P"]
    assert first["cum_n_events"] == 0.0
    assert first["cum_windows_seen"] == 0.0
    assert first["cum_loader_rate"] is None       # no history to divide by

    second = acc.observe(w1)["P"]
    # Only window 0's single event is in the history.
    assert second["cum_n_events"] == 1.0
    assert second["cum_windows_seen"] == 1.0
    assert second["cum_loader_rate"] == 1.0       # 1 loader hit / 1 event
    assert second["cum_staging_rate"] == 0.0

    third = acc.observe(_win([_ev("P", "EVENT_READ", "F4")]))["P"]
    assert third["cum_n_events"] == 3.0           # window 1 now included
    assert third["cum_staging_rate"] == 1 / 3


def test_cumulative_is_per_entity():
    acc = CumulativeSemantics()
    acc.observe(_win([_ev("A", "EVENT_READ", "F1"),
                      _ev("B", "EVENT_READ", "F1")]))
    seen = acc.observe(_win([_ev("A", "EVENT_READ", "F2")]))
    assert seen["A"]["cum_windows_seen"] == 1.0
    assert "B" not in seen                        # B has no event this window


def _cmd_ev(src, dst, cmdline, ts=1.0):
    return Event(src=src, rel="EVENT_EXECUTE", dst=dst, timestamp=ts, attr="",
                 src_type="PROCESS", dst_type="FILE", host="h",
                 cmdline=cmdline, order=0)


def test_cmdline_rarity_is_benign_frequency():
    benign = _win([_cmd_ev("P", "B1", "sleep 1"),
                   _cmd_ev("P", "B2", "sleep 1"),
                   _cmd_ev("P", "B3", "vmstat -m")])
    ref = build_reference([benign])
    assert ref.total_cmd == 3
    # 'sleep 1' seen twice of three -> rarity 1 - 2/3
    assert ref.cmdline_rarity("sleep 1") == 1.0 - 2 / 3
    assert ref.cmdline_rarity("sudo service sshd restart") == 1.0
    # whitespace is collapsed before lookup
    assert ref.cmdline_rarity("  sleep   1 ") == 1.0 - 2 / 3


def test_cmdline_components_are_actor_side():
    ref = build_reference([_win([_cmd_ev("B", "X", "sleep 1")])])
    win = _win([_cmd_ev("P", "BIN", "sudo service sshd restart")])
    out = semantic_components(win, ref)
    # the actor carries the command line; the executed binary does not
    assert out["P"]["cmdline_rarity"] == 1.0
    assert out["P"]["cmdline_rarity_max"] == 1.0
    assert "cmdline_rarity" not in out.get("BIN", {})


def test_cmdline_absent_is_none_not_zero():
    ref = build_reference([_win([_cmd_ev("B", "X", "sleep 1")])])
    out = semantic_components(_win([_ev("P", "F", "/var/log/x")]), ref)
    assert out["P"].get("cmdline_rarity") is None
