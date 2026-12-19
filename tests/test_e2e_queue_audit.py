from __future__ import annotations

import json
import sys
from pathlib import Path

from tools.eval import e2e_queue_audit


def test_e2e_queue_reports_backlog_and_deadline_misses(tmp_path: Path) -> None:
    metrics = {
        "efficiency": {"latency_samples_s": [1.0, 16.0, 2.0]}
    }
    profile = {
        "test_windows": 3,
        "stages": {
            "graph.msg_pass": {"seconds": 3.0, "calls": 12, "share": 0.5}
        },
    }
    ingest = {
        "n_events": 30,
        "windows": [
            {
                "window_idx": 0,
                "parse_seconds": 0.1,
                "window_construction_seconds": 0.1,
            },
            {
                "window_idx": 1,
                "parse_seconds": 0.1,
                "window_construction_seconds": 0.1,
            },
            {
                "window_idx": 2,
                "parse_seconds": 0.1,
                "window_construction_seconds": 0.1,
            },
        ],
    }
    metrics_path = tmp_path / "metrics.json"
    profile_path = tmp_path / "profile.json"
    ingest_path = tmp_path / "ingest.json"
    out = tmp_path / "audit"
    metrics_path.write_text(json.dumps(metrics), encoding="utf-8")
    profile_path.write_text(json.dumps(profile), encoding="utf-8")
    ingest_path.write_text(json.dumps(ingest), encoding="utf-8")
    old_argv = sys.argv
    try:
        sys.argv = [
            "e2e_queue_audit.py",
            "--metrics", str(metrics_path),
            "--profile", str(profile_path),
            "--ingest", str(ingest_path),
            "--out", str(out),
            "--deadline", "15",
        ]
        assert e2e_queue_audit.main() == 0
    finally:
        sys.argv = old_argv

    report = json.loads(out.with_suffix(".json").read_text(encoding="utf-8"))
    assert report["n_windows"] == 3
    assert report["deadline_misses"] >= 1
    assert report["max_backlog_seconds"] > 0
