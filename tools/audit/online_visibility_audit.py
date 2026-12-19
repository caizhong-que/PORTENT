"""Bounded code and data-flow audit for PORTENT's online visibility claims.

This is deliberately narrower than a claim of event-by-event online inference.
PORTENT scores a completed 15-second window; other events in that same window
are visible at scoring time. The audit checks that:

* the target mask is removed from the masked graph;
* cumulative semantics use strictly earlier windows;
* causal sequence prediction for an event is unchanged by later events;
* prefix replay is deterministic when the unseen suffix differs.

Usage:
    python tools/audit/online_visibility_audit.py \
        --out outputs/_review_queue/audits/online_visibility
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

from src.common.types import Event
from src.data.vocab import Vocab
from src.data.windows import Window, Windowizer
from src.models.causal_seq import CausalSeqPredictor
from src.models.event_encoder import EventEncoder
from src.models.semantic_state import CumulativeSemantics


def _require_in_order(text: str, needles: tuple[str, ...], label: str) -> None:
    positions = []
    for needle in needles:
        pos = text.find(needle)
        if pos < 0:
            raise AssertionError(f"{label}: missing marker {needle!r}")
        positions.append(pos)
    if positions != sorted(positions):
        raise AssertionError(f"{label}: markers occur out of order")


def static_code_checks() -> dict:
    run_text = (ROOT / "run.py").read_text(encoding="utf-8")
    semantic_text = (ROOT / "src/models/semantic_state.py").read_text(
        encoding="utf-8"
    )
    graph_text = (ROOT / "src/models/masked_graph.py").read_text(
        encoding="utf-8"
    )

    step_start = run_text.find("def step(win, record: bool")
    step_end = run_text.find("if warmup_windows:", step_start)
    if step_start < 0 or step_end < 0:
        raise AssertionError("could not isolate online_inference.step")
    _require_in_order(
        run_text[step_start:step_end],
        (
            "def step(win, record: bool",
            "res = score_window(",
            "pending_states[v] = st",
            "for v, st in pending_states.items():",
            "history.setdefault(v, []).append(st)",
        ),
        "state history is appended after scoring",
    )
    observe_start = semantic_text.find("def observe(self, win)")
    observe_end = semantic_text.find("return out", observe_start)
    if observe_start < 0 or observe_end < 0:
        raise AssertionError("could not isolate CumulativeSemantics.observe")
    _require_in_order(
        semantic_text[observe_start:observe_end],
        (
            "def observe(self, win)",
            "current = semantic_counts(win)",
            "out[node] = row",
            "totals = self.totals[node]",
            "self.windows_seen[node] += 1",
        ),
        "cumulative values are computed before folding the current window",
    )
    if 'keep_mask = np.asarray(rows["group"]) != mask_b' not in graph_text:
        raise AssertionError("masked graph does not remove the target group")
    if "unmasked" in graph_text and "if unmasked:" not in graph_text:
        raise AssertionError("unmasked graph control is not explicit")
    return {
        "history_append_after_score": True,
        "target_mask_removed_from_edges": True,
        "cumulative_returns_before_update": True,
    }


def _event(src: str, rel: str, dst: str, ts: float, order: int) -> Event:
    return Event(
        src=src,
        rel=rel,
        dst=dst,
        timestamp=ts,
        attr="",
        src_type="PROCESS",
        dst_type="FILE",
        host="audit",
        order=order,
    )


def sequence_future_perturbation() -> dict:
    vocab = Vocab()
    for token in ("OPEN", "READ", "CLOSE"):
        vocab.relation.add(token)
    for token in ("PROCESS", "FILE"):
        vocab.entity_type.add(token)
    vocab.attr.add("")
    vocab.fit_buckets([], [], 2, 2)
    vocab.freeze()
    model = CausalSeqPredictor(
        vocab, EventEncoder(vocab, 16, 2), 16, 2
    ).eval()
    prefix = [
        _event("P", "OPEN", "F", 1.0, 0),
        _event("P", "READ", "F", 2.0, 1),
    ]
    suffix = [_event("P", "CLOSE", "F", 3.0, 2)]
    first = model.forward_node(prefix, "P", 1.0)
    second = model.forward_node(prefix + suffix, "P", 1.0)
    rel_delta = float(
        (first["logp_rel"][0] - second["logp_rel"][0]).abs().max()
    )
    ctr_delta = float(
        (first["logp_ctr"][0] - second["logp_ctr"][0]).abs().max()
    )
    if rel_delta > 1e-6 or ctr_delta > 1e-6:
        raise AssertionError("a later event changed an earlier prediction")
    return {
        "max_rel_logp_delta": rel_delta,
        "max_ctr_logp_delta": ctr_delta,
    }


def cumulative_prefix_check() -> dict:
    prefix = [_event("P", "READ", "F1", 1.0, 0)]
    future = [_event("P", "WRITE", "F2", 16.0, 1)]
    acc = CumulativeSemantics()
    first = acc.observe(
        Window(
            idx=0,
            t_start=0.0,
            t_end=15.0,
            cur_events=prefix,
            ctx_events=prefix,
            eval_nodes={"P", "F1"},
        )
    )["P"]
    second = acc.observe(
        Window(
            idx=1,
            t_start=15.0,
            t_end=30.0,
            cur_events=future,
            ctx_events=prefix + future,
            eval_nodes={"P", "F2"},
        )
    )["P"]
    if first["cum_n_events"] != 0.0:
        raise AssertionError("first window saw its own cumulative events")
    if second["cum_n_events"] != 1.0:
        raise AssertionError("second window did not see exactly its prefix")
    return {
        "window0_cum_n_events": first["cum_n_events"],
        "window1_cum_n_events": second["cum_n_events"],
    }


def prefix_replay_check() -> dict:
    common = [
        _event("P", "OPEN", "F1", 1.0, 0),
        _event("P", "READ", "F1", 2.0, 1),
    ]
    variant_a = common + [_event("P", "WRITE", "F2", 16.0, 2)]
    variant_b = common + [_event("Q", "CONNECT", "N1", 17.0, 2)]

    def first_window(events: list[Event]) -> Window:
        wz = Windowizer(15.0, 3600.0)
        return next(wz.process(iter(events)))

    a = first_window(variant_a)
    b = first_window(variant_b)
    snapshot_a = [(e.src, e.rel, e.dst, e.timestamp) for e in a.cur_events]
    snapshot_b = [(e.src, e.rel, e.dst, e.timestamp) for e in b.cur_events]
    if snapshot_a != snapshot_b:
        raise AssertionError("future suffix changed the completed prefix")
    return {
        "prefix_events": len(snapshot_a),
        "prefix_identical_under_future_change": True,
        "note": (
            "Window scores may change when the prefix itself changes because "
            "scoring occurs at the completed-window boundary; only unseen "
            "future windows were perturbed here."
        ),
    }


def run_unit_tests() -> dict:
    tests = [
        "tests/test_causal.py",
        "tests/test_causal_sequence.py",
        "tests/test_masked_graph.py",
        "tests/test_semantic_state.py",
    ]
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", *tests],
        cwd=ROOT,
        text=True,
        capture_output=True,
    )
    if proc.returncode != 0:
        raise AssertionError(
            "visibility unit tests failed\n"
            + proc.stdout
            + "\n"
            + proc.stderr
        )
    return {"tests": tests, "returncode": proc.returncode}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out", default="outputs/_review_queue/audits/online_visibility"
    )
    args = parser.parse_args()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(17)
    report = {
        "scope": (
            "completed 15-s window scoring with a rolling context graph; "
            "not event-by-event online inference"
        ),
        "static": static_code_checks(),
        "sequence_future_perturbation": sequence_future_perturbation(),
        "cumulative_prefix": cumulative_prefix_check(),
        "prefix_replay": prefix_replay_check(),
        "unit_tests": run_unit_tests(),
    }
    out_json = out.with_suffix(".json")
    out_md = out.with_suffix(".md")
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    out_md.write_text(
        "\n".join(
            [
                "# Online visibility audit",
                "",
                f"Scope: **{report['scope']}**.",
                "",
                "Status: **PASS**.",
                "",
                "- Target mask group is removed from graph edges.",
                "- History is appended only after the current window is scored.",
                "- Cumulative semantics return strictly earlier-window values.",
                "- Later events do not change an earlier causal prediction.",
                "- The completed prefix is unchanged when only future events differ.",
                "",
                "Prefix scores can legitimately change when events inside the "
                "same completed window change; this audit does not claim "
                "event-by-event inference.",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"[ok] wrote {out_json} and {out_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
