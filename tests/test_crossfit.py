"""Tests for chronological cross-fitting (``data.cross_fit``)."""
from __future__ import annotations

from pathlib import Path

import torch
import yaml

import run as R
from src.common.types import Event
from src.data.vocab import Vocab
from src.data.windows import Window


ROOT = Path(__file__).resolve().parents[1]


def _tiny_windows(n: int) -> list[Window]:
    wins = []
    for w in range(n):
        events = [
            Event(src="P1", rel="OPEN", dst=f"F{w}",
                  timestamp=w * 60.0 + 1.0, attr="",
                  src_type="PROCESS", dst_type="FILE", host="h",
                  order=w * 2 + 1),
            Event(src="P1", rel="READ", dst=f"F{w}",
                  timestamp=w * 60.0 + 2.0, attr="",
                  src_type="PROCESS", dst_type="FILE", host="h",
                  order=w * 2 + 2),
        ]
        wins.append(Window(
            idx=w, t_start=w * 60.0, t_end=(w + 1) * 60.0,
            cur_events=events, ctx_events=events,
            eval_nodes={"P1", f"F{w}"},
        ))
    return wins


def _cfg() -> dict:
    cfg = yaml.safe_load(
        (ROOT / "configs/smoke.yaml").read_text(encoding="utf-8")
    )
    cfg["train"]["device"] = "cpu"
    cfg["train"]["epochs"] = 1
    cfg["data"]["cross_fit"] = True
    cfg["data"]["cross_fit_folds"] = 2
    return cfg


def _vocab() -> Vocab:
    vocab = Vocab()
    for token in ("OPEN", "READ"):
        vocab.relation.add(token)
    for token in ("PROCESS", "FILE"):
        vocab.entity_type.add(token)
    vocab.attr.add("")
    vocab.fit_buckets([], [1.0], 3, 3)
    vocab.freeze()
    return vocab


def test_fold_ranges():
    assert R._fold_ranges(6, 2) == [(0, 3), (3, 6)]
    assert R._fold_ranges(5, 3) == [(0, 2), (2, 4), (4, 5)]
    assert R._fold_ranges(2, 5) == [(0, 1), (1, 2)]


def test_train_repr_crossfit_runs_and_selects():
    cfg = _cfg()
    vocab = _vocab()
    wins = _tiny_windows(10)
    parts = {
        "repr_train": wins[:6],
        "model_select": wins[6:8],
        "comp_cal": wins[8:9],
        "trend_train": [],
        "residual_ref": [],
        "score_cal": [],
    }
    seq, graph, info = R.train_repr_crossfit(
        cfg, vocab, parts, torch.device("cpu")
    )
    # K=2 folds over the 8-window pool: only fold 1 has prior training data.
    assert info["usable_folds"] == 1
    assert info["selected_fold"] == 1
    assert 1 in info["fold_val_loss"]
    assert info["fold_val_loss"][1] >= 0.0
    out = seq.forward_batch(
        {"P1": parts["repr_train"][0].cur_events}, cfg["model"]["tau0"]
    )
    assert out and "node_ids" in out


def test_node_type_crossfit_runs():
    cfg = _cfg()
    vocab = _vocab()
    wins = _tiny_windows(8)
    parts = {"repr_train": wins[:5], "model_select": wins[5:6]}
    model, info = R.train_node_type_crossfit(
        cfg, vocab, parts, torch.device("cpu")
    )
    assert info["selected_fold"] == 1
    assert 1 in info["fold_val_loss"]
