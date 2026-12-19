"""Compatibility shim: the tool moved to ``tools/eval/aggregate_runs.py``.

Kept so ``from tools.aggregate_runs import load_runs, summarize``
(used by ``tests/test_tools.py``) keeps working.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "eval"))

from aggregate_runs import load_runs, summarize  # noqa: E402,F401

__all__ = ["load_runs", "summarize"]
