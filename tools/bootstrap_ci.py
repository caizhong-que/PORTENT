"""Compatibility shim: the tool moved to ``tools/eval/bootstrap_ci.py``.

Kept so ``from tools.bootstrap_ci import bootstrap_diff, holm_correct``
(used by ``tests/test_tools.py``) keeps working.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "eval"))

from bootstrap_ci import (  # noqa: E402,F401
    KEY, LABEL, NODE_KEYS, SCORE, WINDOW_KEYS, bootstrap_diff, holm_correct,
    load_units, roc_pr, self_test, thresholds,
)

__all__ = [
    "KEY", "LABEL", "NODE_KEYS", "SCORE", "WINDOW_KEYS", "bootstrap_diff",
    "holm_correct", "load_units", "roc_pr", "self_test", "thresholds",
]
