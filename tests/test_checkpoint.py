"""Tests for model checkpointing (--save-model / --resume / --resume-train)."""
from __future__ import annotations

from pathlib import Path

import torch
import yaml

import run as R
from src.data.vocab import Vocab
from src.data.windows import Window
from src.models.state import BenignCalibrator
from src.common.types import Event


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
    cfg["train"]["epochs"] = 3
    cfg["train"]["lr"] = 0.05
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


def test_best_checkpoint_saved_during_training(tmp_path):
    cfg = _cfg()
    vocab = _vocab()
    wins = _tiny_windows(10)
    parts = {"repr_train": wins[:6], "model_select": wins[6:8]}
    best_path = str(tmp_path / "repr_best.pt")
    seq, graph = R._build_repr_models(cfg, vocab, torch.device("cpu"))
    R.train_repr(cfg, vocab, seq, graph, parts, torch.device("cpu"),
                 best_path=best_path)
    assert Path(best_path).exists()
    payload = R._load_state(best_path)
    for key in ("seq", "graph", "opt", "epoch", "best_val", "patience",
                "vocab", "resumable", "rng_state"):
        assert key in payload, key
    assert payload["resumable"] is True


def test_checkpoint_roundtrip(tmp_path):
    cfg = _cfg()
    vocab = _vocab()
    seq, graph = R._build_repr_models(cfg, vocab, torch.device("cpu"))
    calibrators = {
        c: BenignCalibrator([0.1, 0.2, 0.3])
        for c in ["rel", "ctr", "time", "graph"]
    }
    final_cal = BenignCalibrator([0.1, 0.5, 0.9])
    path = tmp_path / "checkpoint.pt"
    torch.save(
        R.build_checkpoint_payload(
            cfg, vocab, {"seq": seq, "graph": graph}, None, calibrators,
            None, None, final_cal, 0.42,
            "flashrt", "none", "mahalanobis", True,
        ),
        path,
    )
    payload = R._load_state(str(path))
    (rvocab, rmodels, rforecaster, rcal, rrs, rcal2, rfinal,
     rtheta) = R.restore_checkpoint(cfg, payload, torch.device("cpu"))
    assert rtheta == 0.42
    assert rforecaster is None and rrs is None and rcal2 is None
    assert set(rmodels) == {"seq", "graph"}
    # Restored model reproduces the original forward output.
    seq.eval()
    graph.eval()
    win = _tiny_windows(1)[0]
    seqs = {"P1": win.cur_events}
    with torch.no_grad():
        a = seq.forward_batch(seqs, cfg["model"]["tau0"])
        b = rmodels["seq"].forward_batch(seqs, cfg["model"]["tau0"])
    assert a["node_ids"] == b["node_ids"]
    assert torch.allclose(
        a["logp_rel"][a["valid"]], b["logp_rel"][b["valid"]], atol=1e-6
    )


def test_resume_train_continues_from_epoch(tmp_path):
    cfg = _cfg()
    vocab = _vocab()
    wins = _tiny_windows(10)
    parts = {"repr_train": wins[:6], "model_select": wins[6:8]}
    best_path = str(tmp_path / "repr_best.pt")
    seq, graph = R._build_repr_models(cfg, vocab, torch.device("cpu"))
    R.train_repr(cfg, vocab, seq, graph, parts, torch.device("cpu"),
                 best_path=best_path)
    payload = R._load_state(best_path)
    saved_epoch = int(payload["epoch"])
    # Continue training from the saved best epoch with fresh model shells.
    seq2, graph2 = R._build_repr_models(cfg, vocab, torch.device("cpu"))
    R._restore_rng(payload)
    _, _, val_history = R.train_repr(
        cfg, vocab, seq2, graph2, parts, torch.device("cpu"),
        resume=payload, return_info=True,
    )
    # epochs=3, saved at epoch `saved_epoch` -> runs epochs saved+1..2.
    assert len(val_history) == cfg["train"]["epochs"] - saved_epoch - 1
