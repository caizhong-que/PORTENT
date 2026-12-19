"""FLASH-RT end-to-end pipeline (Algorithm 1 + Section 5).

Stages:
  1. Parse raw data (streaming).
  2. Chronological benign split -> {repr_train, model_select, comp_cal,
     trend_train, residual_ref, score_cal}; test = attack period.
  3. Build vocab from benign repr_train ONLY.
  4. Train representation model (L_repr = L_seq + lambda*L_graph).
  5. Generate calibrated states; train trend forecaster; fit residual stats.
  6. Calibrate threshold on benign score_cal ONLY.
  7. Online inference over test (cache-enabled, fresh-verified on a subset).
  8. Evaluate (labels loaded here only) -> metrics.json + predictions.parquet.

No metric is hardcoded. If raw data is missing, parsing raises FileNotFoundError.
"""
from __future__ import annotations

import os

# cuBLAS deterministic workspace: must be set before PyTorch initializes
# cuBLAS, otherwise cuBLAS matmuls are not reproducible run-to-run.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import gc
import hashlib
import json
import os
import random
import time
from collections import defaultdict, deque
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from tqdm.auto import tqdm

from src.data.parser import stream_events
from src.data.vocab import Vocab
from src.data.windows import (Windowizer, Window, node_incident_sequences,
                                node_incident_sequences_recent)
from src.models.event_encoder import EventEncoder, norm_delta
from src.models.causal_seq import CausalSeqPredictor
from src.models.masked_graph import MaskedGraphPredictor, stable_mask_group
from src.models.node_type import NodeTypeClassifier
from src.models.state import (BenignCalibrator, build_state, top_mean,
                              NodeState, COMPONENTS, COMBINE_MODES)
from src.common.prof import PROF
from src.models.semantic_state import (COMPONENT_NAMES as SEMANTIC_COMPONENTS,
                                       CUMULATIVE_COMPONENT_NAMES as SEMANTIC_CUMULATIVE,
                                       CumulativeSemantics,
                                       build_reference as build_semantic_ref,
                                       semantic_components)
from src.models.forecaster import (
    FORECASTERS,
    build_history_tensor,
    build_history_tensor_with_current,
    ResidualScorer,
    final_score,
)
from src.cache.store import (
    LayerwiseCache,
    Layer0Cache,
    OneHopCache,
    cache_correctness,
)
from src.eval.protocol import calibrate_threshold, LabelIndependentEvaluator


# --------------------------------------------------------------------------- #
VARIANTS = ("flashrt", "node_type", "seq", "graph",
            "seq_graph", "unmasked_graph", "flashrt_rep")
COMPONENT_SUPERSET = list(dict.fromkeys([
    "rel", "ctr", "time", "graph",
    "ctr_repeat", "rar_ctr", "rar_rel",
    *SEMANTIC_COMPONENTS,
    *SEMANTIC_CUMULATIVE,
]))
FORECAST_MODES = ("trend_gru", "none", "moving_average", "lstm",
                  "current_state")
RESIDUAL_VARIANTS = ("mahalanobis", "euclidean", "uncentered_mahalanobis")


def variant_components(variant: str, cfg=None) -> list[str]:
    """Behavioral components entering the state for each Table 3 variant.

    ``cfg`` additionally enables the semantic block
    (``model.semantic_components: true``), which appends the object-path /
    lineage / failure components from ``src/models/semantic_state.py`` to
    whatever the variant already uses.
    """
    if variant == "node_type":
        base = ["nodetype"]
    elif variant == "seq":
        base = ["rel", "ctr", "time"]
    elif variant == "graph":
        base = ["graph"]
    elif variant == "flashrt_rep":
        base = ["graph", "time", "ctr_repeat", "rar_ctr", "rar_rel"]
    else:  # flashrt / seq_graph / unmasked_graph
        base = list(COMPONENTS)
    if cfg is not None and bool(
        cfg.get("model", {}).get("semantic_components", False)
    ):
        base = base + [c for c in SEMANTIC_COMPONENTS if c not in base]
        if bool(cfg["model"].get("semantic_cumulative", False)):
            base = base + [
                c for c in SEMANTIC_CUMULATIVE if c not in base
            ]
    return base


def raw_dump_components(variant: str, cfg=None) -> list[str]:
    """Components written by the raw diagnostic dump.

    The default preserves the historical behavior and writes only the state
    components used by the run. The opt-in superset is for same-checkpoint
    state-family analyses: it exports both the strict Seq+Graph core and the
    production interaction/semantic/cumulative blocks without changing any
    score.
    """
    if os.environ.get("FLASHRT_DUMP_COMPONENT_SUPERSET") == "1":
        return list(COMPONENT_SUPERSET)
    return variant_components(variant, cfg)


def default_forecast(variant: str) -> str:
    """FLASH-RT adds past-only forecasting; the ablation rows do not."""
    return "trend_gru" if variant in ("flashrt", "flashrt_rep") else "none"


def _base_weights(cfg) -> np.ndarray | None:
    """Optional per-component weights for A^base (default: equal weight)."""
    w = cfg.get("state", {}).get("base_weights")
    if not w:
        return None
    return np.asarray(w, dtype=np.float64)


def _combine(cfg) -> str:
    """A^base combination mode: ``mean`` (shipped) or ``fisher_fixed``."""
    mode = str(cfg.get("state", {}).get("combine", "mean"))
    if mode not in COMBINE_MODES:
        raise SystemExit(f"state.combine must be one of {COMBINE_MODES}, "
                         f"got {mode!r}")
    return mode


def _rank_by(cfg) -> str:
    """Which final score is used for ranking and for the threshold.

    ``calibrated`` (default) is the shipped behaviour: the final score is run
    through a benign ECDF and both the ranking and ``theta`` live in that
    space. The ECDF saturates - anything above the largest benign score maps to
    exactly 1.0 - which on CADETS collapses the top of the ranking into ties and
    costs entity AP (0.0385 -> 0.2247 on 4/13; see
    `outputs/_audit/v5_offline_optimizations.md`).

    ``raw`` keeps the ranking on the raw mixture ``A^final`` and takes ``theta``
    as the benign ``1-eta`` quantile of *that* distribution, so the false-alarm
    guarantee is unchanged (the threshold is still a benign quantile) while the
    saturation no longer touches the ordering. The calibrated value is still
    written, as ``final_score_cal``, for the ECDF figures.
    """
    mode = str(cfg.get("eval", {}).get("rank_by", "calibrated"))
    if mode not in ("calibrated", "raw"):
        raise SystemExit(f"eval.rank_by must be 'calibrated' or 'raw', "
                         f"got {mode!r}")
    return mode


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _model_fingerprint(model) -> str:
    hasher = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        hasher.update(name.encode("utf-8"))
        array = tensor.detach().cpu().contiguous().numpy()
        hasher.update(array.tobytes())
    return hasher.hexdigest()


def _identity_collate(batch):
    return batch


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def get_device(pref: str) -> torch.device:
    if pref == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


# --------------------------------------------------------------------------- #
def materialize_windows(cfg, benign_only: bool = False,
                        test_only: bool = False,
                        test_stride: int = 0,
                        test_cap: int = 0,
                        benign_offset: int = 0,
                        benign_limit_override: int | None = None,
                        ) -> tuple[list[Window], list[Window]]:
    """Parse the raw stream and build chronological windows."""
    # `test_stride`/`test_cap` keep only a spread-out sample of the test span.
    # Used by the per-epoch test probe (train.epoch_test_probe), which needs
    # test windows available *during* training without materialising the whole
    # stream a second time.
    ds = cfg["data"]["dataset"]
    raw_dir = cfg["data"]["raw_dir"]
    benign_path = cfg["data"].get("benign_path") or os.path.join(
        raw_dir, f"{ds}_benign.jsonl")
    attack_path = cfg["data"].get("attack_path") or os.path.join(
        raw_dir, f"{ds}_attack.jsonl")
    benign_index = cfg["data"].get("benign_index_path")
    attack_index = cfg["data"].get("attack_index_path")
    data_format = cfg["data"].get("format", "")

    max_context_events = int(
        cfg["windows"].get("max_context_events", 0) or 0
    )
    wz = Windowizer(cfg["windows"]["L_w"], cfg["windows"]["L_g"],
                    cfg["windows"]["max_live_windows"],
                    max_context_events=max_context_events,
                    context_policy=cfg["windows"].get("context_policy",
                                                      "recent"),
                    tier_recent_seconds=cfg["windows"].get(
                        "tier_recent_seconds", 300.0),
                    aggregate_events=bool(
                        cfg["windows"].get("aggregate_events", False)),
                    max_unique_events=int(
                        cfg["windows"].get("max_unique_events", 20000) or 0))
    # Split materialization so the caller can train on benign windows, free
    # them, then materialize the test stream (bounds peak RAM on large
    # multi-day corpora: full benign context graphs alone can be ~17GB).
    benign_windows: list[Window] = []
    test_windows: list[Window] = []
    benign_limit = (
        int(benign_limit_override)
        if benign_limit_override is not None else
        int(cfg["data"].get("limit_benign_windows", 0) or 0)
    )
    benign_tail = int(cfg["data"].get("benign_tail_windows", 0) or 0)
    test_offset = int(cfg["data"].get("test_window_offset", 0) or 0)
    test_limit = int(cfg["data"].get("limit_test_windows", 0) or 0)
    if not test_only:
        # Keep the FIRST benign_limit windows (default) or the LAST
        # benign_tail_windows (windows closest to the test period).
        # `benign_offset` skips already materialized windows so a training run
        # can retain the representation split first, release it, then load the
        # calibration split without ever holding both halves at once.
        if benign_tail:
            tail: deque[Window] = deque(maxlen=benign_tail)
            for _w in wz.process(
                stream_events(ds, benign_path, benign_index,
                              data_format=data_format)
            ):
                tail.append(_w)
            benign_windows = list(tail)
            benign_windows = benign_windows[benign_offset:]
            if benign_limit:
                benign_windows = benign_windows[:benign_limit]
        else:
            seen = 0
            for _w in wz.process(
                stream_events(ds, benign_path, benign_index,
                              data_format=data_format)
            ):
                if seen < benign_offset:
                    seen += 1
                    continue
                benign_windows.append(_w)
                seen += 1
                if benign_limit and len(benign_windows) >= benign_limit:
                    break
    if not benign_only:
        wz2 = Windowizer(cfg["windows"]["L_w"], cfg["windows"]["L_g"],
                         cfg["windows"]["max_live_windows"],
                         max_context_events=max_context_events,
                         context_policy=cfg["windows"].get("context_policy",
                                                           "recent"),
                         tier_recent_seconds=cfg["windows"].get(
                             "tier_recent_seconds", 300.0),
                         aggregate_events=bool(
                             cfg["windows"].get("aggregate_events", False)),
                         max_unique_events=int(
                             cfg["windows"].get("max_unique_events", 20000) or 0))
        # Skip pre-offset windows without storing them; stop once the
        # requested test span is complete.
        for _w in wz2.process(
            stream_events(ds, attack_path, attack_index,
                          data_format=data_format)
        ):
            if _w.idx < test_offset:
                continue
            if test_stride and ((_w.idx - test_offset) % test_stride) != 0:
                continue
            test_windows.append(_w)
            if test_cap and len(test_windows) >= test_cap:
                break
            if test_limit and len(test_windows) >= test_limit:
                break

    return benign_windows, test_windows


def stream_benign_windows(cfg, offset: int = 0,
                          limit: int = 0) -> Iterator[Window]:
    """Replay a contiguous benign window range without retaining it."""
    ds = cfg["data"]["dataset"]
    raw_dir = cfg["data"]["raw_dir"]
    benign_path = cfg["data"].get("benign_path") or os.path.join(
        raw_dir, f"{ds}_benign.jsonl")
    wz = Windowizer(
        cfg["windows"]["L_w"], cfg["windows"]["L_g"],
        cfg["windows"]["max_live_windows"],
        max_context_events=int(
            cfg["windows"].get("max_context_events", 0) or 0
        ),
        context_policy=cfg["windows"].get("context_policy", "recent"),
        tier_recent_seconds=cfg["windows"].get(
            "tier_recent_seconds", 300.0),
        aggregate_events=bool(
            cfg["windows"].get("aggregate_events", False)),
        max_unique_events=int(
            cfg["windows"].get("max_unique_events", 20000) or 0),
    )
    emitted = 0
    for idx, win in enumerate(wz.process(stream_events(
        ds, benign_path, cfg["data"].get("benign_index_path"),
        data_format=cfg["data"].get("format", ""),
    ))):
        if idx < offset:
            continue
        yield win
        emitted += 1
        if limit and emitted >= limit:
            return


class ReplayableWindowRange:
    """A re-iterable view over a fixed contiguous benign window range."""

    def __init__(self, cfg, offset: int, count: int):
        self.cfg = cfg
        self.offset = int(offset)
        self.count = int(count)

    def __len__(self) -> int:
        return self.count

    def __iter__(self):
        return stream_benign_windows(
            self.cfg, offset=self.offset, limit=self.count
        )


def _window_batches(windows, batch_size: int):
    """Yield fixed-size window batches from a list or replayable range."""
    batch = []
    for win in windows:
        batch.append(win)
        if len(batch) >= batch_size:
            yield batch
            batch = []
    if batch:
        yield batch


def chronological_split(windows: list[Window], fracs: dict) -> dict:
    n = len(windows)
    order = ["repr_train", "model_select", "comp_cal",
             "trend_train", "residual_ref", "score_cal"]
    parts = {}
    idx = 0
    for name in order:
        take = int(round(fracs[name] * n))
        parts[name] = windows[idx: idx + take]
        idx += take
    return parts


def chronological_split_counts(n: int, fracs: dict) -> dict[str, int]:
    """Return the same partition sizes used by `chronological_split`."""
    order = ["repr_train", "model_select", "comp_cal",
             "trend_train", "residual_ref", "score_cal"]
    return {
        name: int(round(float(fracs[name]) * n))
        for name in order
    }


def slice_partition_counts(windows: list[Window],
                           counts: dict[str, int],
                           names: tuple[str, ...]) -> dict:
    parts = {}
    idx = 0
    for name in names:
        take = int(counts[name])
        parts[name] = windows[idx: idx + take]
        idx += take
    if idx > len(windows):
        raise ValueError(
            f"partition slice needs {idx} windows, found {len(windows)}"
        )
    return parts


def merge_semantic_reference(dst, src):
    """Merge two benign-only path/exec/cmdline references in place."""
    dst.classes.update(src.classes)
    dst.execs.update(src.execs)
    dst.cmdlines.update(src.cmdlines)
    dst.total += src.total
    dst.total_exec += src.total_exec
    dst.total_cmd += src.total_cmd
    return dst


def stream_test_windows(cfg):
    """Yield test windows one at a time without retaining their context.

    This is the streaming counterpart of ``materialize_windows(test_only=True)``.
    The Windowizer keeps a single rolling context deque; each yielded window is
    scored by the consumer and its ``ctx_events`` can then be released, so peak
    memory is bounded by one context graph rather than the whole test stream.
    """
    ds = cfg["data"]["dataset"]
    raw_dir = cfg["data"]["raw_dir"]
    attack_path = cfg["data"].get("attack_path") or os.path.join(
        raw_dir, f"{ds}_attack.jsonl")
    attack_index = cfg["data"].get("attack_index_path")
    data_format = cfg["data"].get("format", "")
    wz = Windowizer(
        cfg["windows"]["L_w"], cfg["windows"]["L_g"],
        cfg["windows"]["max_live_windows"],
        max_context_events=int(
            cfg["windows"].get("max_context_events", 0) or 0),
        context_policy=cfg["windows"].get("context_policy", "recent"),
        tier_recent_seconds=cfg["windows"].get("tier_recent_seconds", 300.0),
        aggregate_events=bool(
            cfg["windows"].get("aggregate_events", False)),
        max_unique_events=int(
            cfg["windows"].get("max_unique_events", 20000) or 0),
    )
    offset = int(cfg["data"].get("test_window_offset", 0) or 0)
    limit = int(cfg["data"].get("limit_test_windows", 0) or 0)
    emitted = 0
    for win in wz.process(
        stream_events(ds, attack_path, attack_index, data_format=data_format)
    ):
        if win.idx < offset:
            win.ctx_events.clear()
            continue
        yield win
        emitted += 1
        if limit and emitted >= limit:
            break


# --------------------------------------------------------------------------- #
@torch.no_grad()
def probe_test_components(cfg, vocab, seq_model, graph_model, windows,
                          device) -> dict:
    """Node-window AUROC of the *raw* representation components on test windows.

    Diagnostic only, and deliberately outside the pipeline's data flow:

    * it reads test labels, so its output must never feed early stopping,
      model selection, calibration or thresholds - it is written to a sibling
      `epoch_probe.json`, not into the checkpoint;
    * it runs before the calibrators exist, so it scores the raw component
      values rather than `final_score`. That is the point: the question is
      whether the representation's detection quality tracks the validation
      loss, which is a prediction loss over a different objective.
    """
    seqs_by_window: list[dict] = []
    pred_ctx = {}
    for win in windows:
        hosts = _host_map(win)
        for v in win.eval_nodes:
            key = (win.idx, hosts.get(v, "<UNK>"), v)
            pred_ctx[key] = {"t_end": win.t_end,
                             "host": hosts.get(v, "<UNK>"), "entity": v,
                             "window_idx": win.idx}
        seqs_by_window.append(win)
    if not pred_ctx:
        return {}
    try:
        label_map, _stages = load_labels(cfg, pred_context=pred_ctx)
    except FileNotFoundError:
        return {}
    comps = ["rel", "ctr", "time", "graph"]
    scores: dict[str, list] = {c: [] for c in comps}
    labels: list[int] = []
    for win in seqs_by_window:
        res = score_window_states(
            cfg, vocab, seq_model, graph_model, win, None, device,
            components=comps)
        hosts = _host_map(win)
        for v, (raw, _state) in res.items():
            key = (win.idx, hosts.get(v, "<UNK>"), v)
            # Missing key means a benign node-window, not an unlabelled one:
            # the Cadets UUID-list loader only returns the malicious entities,
            # so `label_map` has no entries for negatives. The evaluation path
            # uses the same expression (``label_map.get(k, 0)``); skipping
            # instead made every probed row positive and every AUROC undefined.
            labels.append(int(label_map.get(key, 0)))
            for c in comps:
                scores[c].append(raw.get(c))
    out = {}
    from sklearn.metrics import roc_auc_score
    for c in comps:
        vals = np.array([np.nan if s is None else float(s) for s in scores[c]],
                        dtype=float)
        ok = ~np.isnan(vals)
        if ok.sum() < 2 or len(set(np.asarray(labels)[ok].tolist())) < 2:
            out[c] = None
            continue
        out[c] = round(float(roc_auc_score(np.asarray(labels)[ok], vals[ok])), 4)
    out["_n"] = int(len(labels))
    out["_pos"] = int(sum(labels))
    return out


def train_repr(cfg, vocab, seq_model, graph_model, parts, device,
               components: list[str] | None = None,
               unmasked: bool = False, return_info: bool = False,
               resume: dict | None = None, best_path: str | None = None,
               probe_windows: list | None = None,
               probe_interval: int = 1, probe_sink: list | None = None):
    loss_cfg, train_cfg = cfg["loss"], cfg["train"]
    tau0 = cfg["model"]["tau0"]
    B_g = cfg["model"]["B_g"]
    beta = loss_cfg["beta"]
    max_batch_events = int(train_cfg.get("max_batch_events", 0) or 0)
    sequence_limit = int(cfg["model"].get("sequence_limit", 0) or 0)
    amp = bool(train_cfg.get("amp", False)) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    seen_ids = set()
    params = []
    for param in list(seq_model.parameters()) + list(graph_model.parameters()):
        if id(param) not in seen_ids:
            seen_ids.add(id(param))
            params.append(param)
    opt = torch.optim.AdamW(params, lr=train_cfg["lr"],
                            weight_decay=train_cfg["weight_decay"])
    best_val = float("inf")
    patience = 0
    best_epoch = 0
    val_history: list[float] = []
    start_epoch = 0
    if resume is not None:
        seq_model.load_state_dict(resume["seq"])
        graph_model.load_state_dict(resume["graph"])
        opt.load_state_dict(resume["opt"])
        if "scaler" in resume:
            scaler.load_state_dict(resume["scaler"])
        best_val = float(resume["best_val"])
        patience = int(resume["patience"])
        best_epoch = int(resume["best_epoch"])
        start_epoch = int(resume["epoch"]) + 1
        print(f"[repr] resuming from epoch {start_epoch} "
              f"(best_val={best_val:.4f})")
    use_seq = components is None or bool(
        {"rel", "ctr", "time"} & set(components)
    )
    use_graph = components is None or ("graph" in components)

    def epoch_pass(wins, train: bool):
        seq_model.train(train)
        graph_model.train(train)
        total, count = 0.0, 0
        batch_windows = max(
            1, int(train_cfg.get("batch_windows", 1))
        )
        loader = _window_batches(wins, batch_windows)
        if train:
            opt.zero_grad(set_to_none=True)
            pending_steps = 0
        iterator = tqdm(
            loader,
            desc=f"[repr] {'train' if train else 'valid'}",
            total=(len(wins) + batch_windows - 1) // batch_windows,
            leave=False,
        )
        for window_batch in iterator:
            for win in window_batch:
                seqs = node_incident_sequences(win)
                # The sequence branch may be fed the node's recent causal
                # history instead of only the current window; the graph branch
                # keeps the current-window views so the two channels stay
                # separable in an ablation.
                seqs_branch = _sequence_input(cfg, win, seqs)
                batch_nodes = [(seqs_branch[v], v) for v in seqs_branch]
                if not batch_nodes:
                    continue
                with torch.autocast(
                    device_type="cuda",
                    dtype=torch.float16,
                    enabled=amp,
                ):
                    l_seq = 0.0
                    if use_seq:
                        l_seq = seq_model.loss(
                            batch_nodes, tau0, loss_cfg["lambda_rel"],
                            loss_cfg["lambda_ctr"], loss_cfg["lambda_time"],
                            loss_cfg["huber_kappa"],
                            max_batch_events=max_batch_events,
                            sequence_limit=sequence_limit,
                        )

                    l_graph = 0.0
                    if use_graph:
                        mb = win.idx % B_g
                        targets = {
                            e.src for e in win.cur_events
                            if stable_mask_group(e, B_g) == mb
                        }
                        targets |= {
                            e.dst for e in win.cur_events
                            if stable_mask_group(e, B_g) == mb
                        }
                        H, idx, etype = graph_model(
                            win, mb, seqs, seq_model, tau0, targets, B_g,
                            sequence_limit=sequence_limit,
                            max_batch_events=max_batch_events,
                            unmasked=unmasked,
                        )
                        dec = graph_model.decode_masked(
                            H, idx, etype, win, mb, B_g
                        )
                        if dec:
                            l_graph = sum(
                                beta["rel"] * -d["lp_rel"][d["y_rel"]]
                                + beta["role"] * -d["lp_role"][d["y_role"]]
                                + beta["ctr"] * -d["lp_ctr"][d["y_ctr"]]
                                + beta["time"] * -d["lp_time"][d["y_time"]]
                                for d in dec
                            ) / len(dec)
                    dev = seq_model.head_rel.weight.device
                    l_seq_t = (
                        l_seq
                        if isinstance(l_seq, torch.Tensor)
                        else torch.tensor(0.0, device=dev)
                    )
                    l_graph_t = (
                        l_graph
                        if isinstance(l_graph, torch.Tensor)
                        else torch.tensor(0.0, device=dev)
                    )
                    loss = l_seq_t + loss_cfg["lambda_graph"] * l_graph_t
                if train:
                    if loss.requires_grad:
                        scaler.scale(loss / batch_windows).backward()
                        pending_steps += 1
                    if pending_steps >= batch_windows:
                        scaler.step(opt)
                        scaler.update()
                        opt.zero_grad(set_to_none=True)
                        pending_steps = 0
                total += float(loss)
                count += 1
        if train and pending_steps:
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
        return total / max(1, count)

    for ep in range(start_epoch, train_cfg["epochs"]):
        train_loss = epoch_pass(parts["repr_train"], True)
        with torch.no_grad():
            val_loss = epoch_pass(parts["model_select"], False)
        print(f"[repr] epoch {ep} train={train_loss:.4f} val={val_loss:.4f}")
        if probe_windows and (ep % max(1, probe_interval) == 0):
            probe = probe_test_components(
                cfg, vocab, seq_model, graph_model, probe_windows, device)
            record = {"epoch": ep, "val": float(val_loss),
                      "train": float(train_loss), **probe}
            if probe_sink is not None:
                probe_sink.append(record)
            else:
                probe_history.append(record)
            print(f"[probe] epoch {ep} val={val_loss:.4f} "
                  f"test-AUROC graph={probe.get('graph')} "
                  f"rel={probe.get('rel')} ctr={probe.get('ctr')} "
                  f"time={probe.get('time')} "
                  f"(n={probe.get('_n')}, pos={probe.get('_pos')})")
        val_history.append(float(val_loss))
        if val_loss < best_val - 1e-4:
            best_val = val_loss
            best_epoch = ep
            patience = 0
            if best_path is not None:
                payload = {
                    "seq": seq_model.state_dict(),
                    "graph": graph_model.state_dict(),
                    "opt": opt.state_dict(),
                    "scaler": scaler.state_dict(),
                    "epoch": ep,
                    "best_epoch": best_epoch,
                    "best_val": best_val,
                    "patience": patience,
                    "vocab": vocab,
                    "resumable": True,
                }
                payload.update(_rng_payload())
                _save_state(best_path, payload)
        else:
            patience += 1
            if patience >= train_cfg["early_stop_patience"]:
                print("[repr] early stopping")
                break
    if return_info:
        return best_val, best_epoch, val_history
    return best_val, best_epoch, val_history


# --------------------------------------------------------------------------- #
def _sequence_input(cfg, win: Window, seqs_window: dict) -> dict:
    """Sequence-branch input for one window.

    ``model.sequence_mode: window`` keeps the shipped behaviour (the node's
    events inside the current 15-s window). ``recent_k`` extends it to the
    node's most recent ``model.sequence_k`` incident events inside the context
    horizon, which is what makes the sequence branch a model of the same
    temporal extent as the graph branch. The graph branch is not affected.
    """
    if str(cfg["model"].get("sequence_mode", "window")) != "recent_k":
        return seqs_window
    k = int(cfg["model"].get("sequence_k", 64) or 0)
    return node_incident_sequences_recent(win, k)


@torch.no_grad()
def score_window_states(cfg, vocab, seq_model, graph_model, win, calibrators,
                        device, cache=None, cfg_id="", window_idx=0,
                        components: list[str] | None = None,
                        unmasked: bool = False, semantic_ref=None,
                        semantic_acc=None):
    """Compute raw component vectors and (calibrated) states for eval nodes."""
    tau0 = cfg["model"]["tau0"]
    B_g = cfg["model"]["B_g"]
    K_a = cfg["aggregate"]["K_a"]
    beta = cfg["loss"]["beta"]
    max_batch_events = int(cfg["train"].get("max_batch_events", 0) or 0)
    sequence_limit = int(cfg["model"].get("sequence_limit", 0) or 0)
    with PROF("window.seqs"):
        seqs = node_incident_sequences(win)
    comps = list(COMPONENTS) if components is None else list(components)
    use_seq = bool({"rel", "ctr", "time"} & set(comps))
    use_graph = "graph" in comps

    per_node_raw: dict[str, dict[str, list]] = {
        v: {"rel": [], "ctr": [], "time": [], "graph": []}
        for v in win.eval_nodes
    }

    if use_seq:
        seqs_branch = _sequence_input(cfg, win, seqs)
        seqs_by_focal = {
            v: seqs_branch[v] for v in win.eval_nodes if seqs_branch.get(v)
        }
        _seq_t0 = PROF.start()
        for batch_out, is_first, _ in seq_model.iter_batches(
            seqs_by_focal, tau0,
            max_batch_events=max_batch_events,
            sequence_limit=sequence_limit,
        ):
            for batch_index, v in enumerate(batch_out["node_ids"]):
                length = int(batch_out["lengths"][batch_index])
                logp_rel_row = batch_out["logp_rel"][batch_index]
                logp_ctr_row = batch_out["logp_ctr"][batch_index]
                rel_t_row = batch_out["rel_t"][batch_index]
                ctr_t_row = batch_out["ctr_t"][batch_index]
                delta_t_row = batch_out["delta_t"][batch_index]
                delta_hat_row = batch_out["delta_hat"][batch_index]
                rel_surp = -logp_rel_row[:length].gather(
                    1, rel_t_row[:length].unsqueeze(1)
                ).squeeze(1)
                ctr_surp = -logp_ctr_row[:length].gather(
                    1, ctr_t_row[:length].unsqueeze(1)
                ).squeeze(1)
                per_node_raw[v]["rel"].extend(rel_surp.tolist())
                per_node_raw[v]["ctr"].extend(ctr_surp.tolist())
                if is_first:
                    diff = (
                        delta_t_row[1:length] - delta_hat_row[1:length]
                    ).abs()
                else:
                    diff = (
                        delta_t_row[:length] - delta_hat_row[:length]
                    ).abs()
                per_node_raw[v]["time"].extend(diff.tolist())
        PROF.add("window.seq_branch", _seq_t0)

    if use_graph:
        for mb in range(B_g):
            targets = {e.src for e in win.cur_events
                       if stable_mask_group(e, B_g) == mb}
            targets |= {e.dst for e in win.cur_events
                        if stable_mask_group(e, B_g) == mb}
            H, idx, etype = graph_model(
                win, mb, seqs, seq_model, tau0, targets, B_g,
                cache=cache, cfg_id=cfg_id, window_idx=window_idx,
                sequence_limit=sequence_limit,
                max_batch_events=max_batch_events,
                unmasked=unmasked,
            )
            with PROF("window.decode"):
                dec = graph_model.decode_masked(H, idx, etype, win, mb, B_g)
            for d in dec:
                v = d["focal"]
                if v not in per_node_raw:
                    continue
                g_err = float(
                    beta["rel"] * -d["lp_rel"][d["y_rel"]]
                    + beta["role"] * -d["lp_role"][d["y_role"]]
                    + beta["ctr"] * -d["lp_ctr"][d["y_ctr"]]
                    + beta["time"] * -d["lp_time"][d["y_time"]]
                )
                per_node_raw[v]["graph"].append(g_err)

    raw_by_node: dict[str, dict[str, float | None]] = {}
    for v in win.eval_nodes:
        raw_by_node[v] = {
            comp: top_mean(per_node_raw[v].get(comp, []), K_a)
            for comp in comps
        }
        # Diagnostic-only: retain both strict-model error families so a
        # superset dump can support same-checkpoint state ablations. These
        # keys do not enter build_state unless explicitly selected in comps.
        for comp in ("rel", "ctr", "time", "graph"):
            if comp not in raw_by_node[v]:
                raw_by_node[v][comp] = top_mean(
                    per_node_raw[v].get(comp, []), K_a
                )
        # Diagnostic-only activity covariate for density-matched calibration.
        # build_state ignores keys outside `components`.
        raw_by_node[v]["_n_events"] = float(
            win.raw_cur_n or len(win.cur_events))
        # Per-event maxima and event counts (ORTHRUS-style edge-level signal
        # and activity normalization). Kept as pseudo-components so
        # debug/analysis paths can inspect them without going through
        # calibration (build_state only reads `comps` keys).
        for comp in ("rel", "ctr", "time", "graph"):
            vals = per_node_raw[v].get(comp, [])
            if vals:
                raw_by_node[v][f"{comp}_event_max"] = float(max(vals))
                raw_by_node[v][f"{comp}_n"] = float(len(vals))

    # Model-free components. Factored out so offline analyses can compute
    # exactly the same quantities without a model - the three counting
    # components and the 15 semantic ones are identical across models
    # (tools/analysis/component_model_dependence.py).
    _mf_t0 = PROF.start()
    add_model_free_components(vocab, win, raw_by_node,
                              semantic_ref=semantic_ref,
                              semantic_acc=semantic_acc)
    PROF.add("window.modelfree", _mf_t0)
    hosts = _host_map(win)
    results = {}
    with PROF("window.state"):
        for v in win.eval_nodes:
            raw = raw_by_node[v]
            state = None
            if calibrators is not None:
                key = (win.idx, hosts.get(v, "<UNK>"), v)
                state = build_state(
                    raw, calibrators, key, win.t_end,
                    components=comps,
                    include_mask=bool(
                        cfg.get("state", {}).get("include_mask", True)
                    ),
                    base_weights=_base_weights(cfg),
                    combine=_combine(cfg),
                )
            results[v] = (raw, state)
    return results


def add_model_free_components(vocab, win, raw_by_node,
                              semantic_ref=None, semantic_acc=None) -> None:
    """Add the model-free components to ``raw_by_node`` in place.

    Attack nodes connect to rare but fixed counterpart types, so they are
    highly repetitive and their counterpart types are rare in benign data.
    Everything here is built from the window's own events plus benign
    frequency tables (label-free), and is therefore independent of the trained
    model, unlike ``graph`` and ``time``.
    """
    tf = getattr(vocab, "type_freq", {}) or {}
    rf = getattr(vocab, "rel_freq", {}) or {}
    ctr_types: dict[str, list[str]] = {}
    rel_events: dict[str, list[str]] = {}
    evs = win.raw_cur_events or win.cur_events
    for e in evs:
        ctr_types.setdefault(e.src, []).append(e.dst_type)
        ctr_types.setdefault(e.dst, []).append(e.src_type)
        rel_events.setdefault(e.src, []).append(e.rel)
        rel_events.setdefault(e.dst, []).append(e.rel)
    for v in win.eval_nodes:
        cts = ctr_types.get(v)
        if cts:
            n = len(cts)
            raw_by_node[v]["ctr_repeat"] = float(1.0 - len(set(cts)) / n)
            raw_by_node[v]["rar_ctr"] = float(
                np.mean([1.0 - tf.get(t, 0.0) for t in cts]))
        rls = rel_events.get(v)
        if rls:
            raw_by_node[v]["rar_rel"] = float(
                np.mean([1.0 - rf.get(r, 0.0) for r in rls]))

    # Semantic block (object path class, lineage, failure rate). The values are
    # computed from the same current-window events and the *benign* path
    # frequency table, so they enter the state as label-free components with
    # their own benign calibrators, exactly like the rarity block above.
    if semantic_ref is not None:
        sem = semantic_components(win, semantic_ref)
        for v in win.eval_nodes:
            vals = sem.get(v)
            if vals is None:
                continue
            for name, value in vals.items():
                raw_by_node[v][name] = value
    # Cumulative counterparts: accumulated over strictly earlier windows, so
    # the accumulator is advanced after the current window has been read.
    if semantic_acc is not None:
        cum = semantic_acc.observe(win)
        for v in win.eval_nodes:
            vals = cum.get(v)
            if vals is None:
                continue
            for name, value in vals.items():
                raw_by_node[v][name] = value


def _host_map(win: Window) -> dict[str, str]:
    """Precompute host per node for a window (O(E) instead of O(V*E))."""
    hosts: dict[str, str] = {}
    for e in win.cur_events:
        hosts.setdefault(e.src, e.host)
        hosts.setdefault(e.dst, e.host)
    return hosts


# --------------------------------------------------------------------------- #
def score_window_node_type(cfg, vocab, node_type_model, win, tau0, K_a,
                           max_batch_events: int = 0):
    """Raw NodeType surprisal per eval node (Table 3 baseline)."""
    per_node: dict[str, list[float]] = {v: [] for v in win.eval_nodes}
    seqs = node_incident_sequences(win)
    seqs_by_focal = {
        v: seqs[v] for v in win.eval_nodes if seqs.get(v)
    }
    for out, _ in node_type_model.iter_batches(
        seqs_by_focal, tau0, max_batch_events
    ):
        for batch_index, v in enumerate(out["node_ids"]):
            length = int(out["lengths"][batch_index])
            logp_row = out["logp"][batch_index]
            type_row = out["type_t"][batch_index]
            for i in range(length):
                per_node[v].append(float(-logp_row[i, type_row[i]]))
    return {
        v: {"nodetype": top_mean(per_node[v], K_a)}
        for v in win.eval_nodes
    }


def score_window(cfg, vocab, models: dict, variant: str, win, calibrators,
                 device, cache=None, cfg_id="", window_idx=0,
                 semantic_ref=None, semantic_acc=None):
    """Dispatch scoring for a controlled variant (Tables 3/4)."""
    if variant == "node_type":
        raw_rows = score_window_node_type(
            cfg, vocab, models["node_type"], win,
            cfg["model"]["tau0"], cfg["aggregate"]["K_a"],
            max_batch_events=int(
                cfg["train"].get("max_batch_events", 0) or 0
            ),
        )
        comps = ["nodetype"]
        include_mask = bool(cfg.get("state", {}).get("include_mask", True))
        hosts = _host_map(win)
        results = {}
        for v, raw in raw_rows.items():
            state = None
            if calibrators is not None:
                key = (win.idx, hosts.get(v, "<UNK>"), v)
                state = build_state(
                    raw, calibrators, key, win.t_end,
                    components=comps, include_mask=include_mask,
                    base_weights=_base_weights(cfg),
                    combine=_combine(cfg),
                )
            results[v] = (raw, state)
        return results
    return score_window_states(
        cfg, vocab, models["seq"], models["graph"], win, calibrators,
        device, cache=cache, cfg_id=cfg_id, window_idx=window_idx,
        components=variant_components(variant, cfg),
        unmasked=(variant == "unmasked_graph"),
        semantic_ref=semantic_ref,
        semantic_acc=semantic_acc,
    )


def collect_raw_benign_states(cfg, vocab, models, variant,
                              partitions: dict[str, list[Window]],
                              device, semantic_ref=None) -> dict[str, list]:
    """Score each benign window exactly once and bucket raw components."""
    output: dict[str, list] = {name: [] for name in partitions}
    total_windows = sum(len(windows) for windows in partitions.values())
    iterator = tqdm(
        total=total_windows,
        desc="[state] benign windows",
        leave=False,
    )
    for name, windows in partitions.items():
        # One accumulator per partition: the partitions are disjoint
        # chronological segments of the benign stream, so "strictly earlier
        # windows" means earlier within the segment, matching the offline
        # feature table's per-stream cumsum.
        acc = CumulativeSemantics() if semantic_ref is not None else None
        for win in sorted(windows, key=lambda w: w.t_end):
            res = score_window(cfg, vocab, models, variant, win, None,
                               device, semantic_ref=semantic_ref,
                               semantic_acc=acc)
            hosts = _host_map(win)
            for v, (raw, _) in res.items():
                key = (win.idx, hosts.get(v, "<UNK>"), v)
                output[name].append((key, raw, win.t_end))
            iterator.update(1)
            # Release the context graph; raw components are already extracted.
            win.ctx_events.clear()
            win.cur_events.clear()
            win.raw_cur_events.clear()
    iterator.close()
    return output


def fit_component_calibrators_from_raw(
    raw_rows: list,
    components: list[str] | None = None,
) -> dict[str, BenignCalibrator]:
    comps = list(COMPONENTS) if components is None else list(components)
    buckets = {c: [] for c in comps}
    for _, raw, _ in raw_rows:
        for c in comps:
            if raw.get(c) is not None:
                buckets[c].append(raw[c])
    return {c: BenignCalibrator(buckets[c]) for c in comps}


def build_states_from_raw(
    raw_rows: list,
    calibrators: dict[str, BenignCalibrator],
    components: list[str] | None = None,
    include_mask: bool = True,
    base_weights: np.ndarray | None = None,
    combine: str = "mean",
) -> dict[str, list[NodeState]]:
    per_entity: dict[str, list[NodeState]] = {}
    for key, raw, t_end in raw_rows:
        state = build_state(
            raw, calibrators, key, t_end,
            components=components, include_mask=include_mask,
            base_weights=base_weights,
            combine=combine,
        )
        per_entity.setdefault(key[2], []).append(state)
    return per_entity


def dump_component_states(
    path: str,
    raw_partitions: dict[str, list],
    calibrators: dict[str, BenignCalibrator],
    components: list[str],
    include_mask: bool,
    base_weights: np.ndarray | None,
    combine: str = "mean",
) -> None:
    """Dump the benign partitions' component vectors for offline analysis.

    One row per (partition, window_idx, entity) carrying the calibrated
    component vector ``z``, the availability mask ``b`` and ``A^base``. These
    are the quantities a *label-free* combination rule (e.g. a benign
    one-class / Mahalanobis model) has to be fitted on, so they must be stored
    rather than only the fitted calibrator objects.
    """
    rows = []
    for name, raw_rows in raw_partitions.items():
        for key, raw, t_end in raw_rows:
            state = build_state(
                raw, calibrators, key, t_end,
                components=components, include_mask=include_mask,
                base_weights=base_weights,
                combine=combine,
            )
            rows.append({
                "partition": name,
                "window_idx": int(key[0]),
                "host": str(key[1]),
                "entity": str(key[2]),
                "t_end": float(t_end),
                "base_score": float(state.base),
                "z": [float(x) for x in np.asarray(state.z)],
                "b": [float(x) for x in np.asarray(state.b)],
            })
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(out, index=False)
    print(f"[dump-components] {len(rows)} benign node-window rows -> {out}")


def dump_raw_rows(path: str, raw_rows: list, components: list[str],
                  partition: str = "test") -> None:
    """Write raw (pre-calibration) component values for offline repair."""
    rows = []
    for key, raw, t_end in raw_rows:
        row = {
            "partition": partition,
            "window_idx": int(key[0]),
            "host": str(key[1]),
            "entity": str(key[2]),
            "t_end": float(t_end),
            "n_events": float(raw.get("_n_events", 0.0)),
        }
        for comp in components:
            row[comp] = (
                None if raw.get(comp) is None else float(raw[comp])
            )
        rows.append(row)
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(out, index=False)
    print(f"[dump-raw] {len(rows)} {partition} rows -> {out}")


def train_trend(cfg, forecaster, per_entity_states, device,
                forecast_mode: str = "trend_gru") -> bool:
    H = cfg["forecast"]["H"]
    H_min = cfg["forecast"]["H_min"]
    params = list(forecaster.parameters())
    opt = (
        torch.optim.AdamW(
            params, lr=cfg["train"]["lr"],
            weight_decay=cfg["train"]["weight_decay"],
        )
        if params else None
    )
    samples = []
    for states in per_entity_states.values():
        for i in range(len(states)):
            if i >= H_min:
                hist = states[:i]
                if forecast_mode == "current_state":
                    vecs, gaps, cur_gap = build_history_tensor_with_current(
                        hist, states[i], H)
                else:
                    vecs, gaps, cur_gap = build_history_tensor(
                        hist, states[i].t_end, H)
                samples.append((vecs, gaps, cur_gap, states[i].vec))
    if not samples:
        print("[trend] insufficient history; skipping trend training")
        return False

    by_length: dict[int, list] = {}
    for sample in samples:
        by_length.setdefault(sample[0].shape[0], []).append(sample)

    batch_size = max(1, int(cfg["train"]["batch_windows"]))
    for ep in range(cfg["train"]["epochs"]):
        total = 0.0
        for group in by_length.values():
            random.shuffle(group)
            for start in range(0, len(group), batch_size):
                batch = group[start:start + batch_size]
                vecs = np.stack([s[0] for s in batch])
                gaps = np.stack([s[1] for s in batch])
                cur_gaps = np.array(
                    [[s[2][0, 0]] for s in batch], dtype=np.float32)
                targets = np.stack([s[3] for s in batch])
                hv = torch.tensor(vecs, dtype=torch.float32, device=device)
                g = torch.tensor(gaps, dtype=torch.float32, device=device)
                cg = torch.tensor(cur_gaps, dtype=torch.float32, device=device)
                tgt = torch.tensor(targets, dtype=torch.float32, device=device)
                pred = forecaster(hv, g, cg)
                loss = torch.mean((pred - tgt) ** 2)
                if opt is not None:
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                total += float(loss) * len(batch)
        print(f"[trend] epoch {ep} loss={total / max(1, len(samples)):.4f}")
    return True


def fit_residual_stats(cfg, forecaster, per_entity_states, device,
                       residual_variant: str = "mahalanobis",
                       forecast_mode: str = "trend_gru"):
    """Residual mean/cov from OUT-OF-SAMPLE benign forecasts (residual_ref)."""
    H = cfg["forecast"]["H"]
    H_min = cfg["forecast"]["H_min"]
    resids = []
    forecaster.eval()
    with torch.no_grad():
        for states in per_entity_states.values():
            for i in range(len(states)):
                if i >= H_min:
                    hist = states[:i]
                    if forecast_mode == "current_state":
                        vecs, gaps, cur_gap = build_history_tensor_with_current(
                            hist, states[i], H)
                    else:
                        vecs, gaps, cur_gap = build_history_tensor(
                            hist, states[i].t_end, H)
                    hv = torch.tensor(vecs, dtype=torch.float32,
                                      device=device).unsqueeze(0)
                    g = torch.tensor(gaps, dtype=torch.float32,
                                     device=device).unsqueeze(0)
                    cg = torch.tensor(cur_gap, dtype=torch.float32,
                                      device=device)
                    pred = forecaster(hv, g, cg).squeeze(0).cpu().numpy()
                    resids.append(states[i].vec - pred)
    if not resids:
        return None, None
    resids = np.stack(resids, axis=0)
    scorer = ResidualScorer.fit(
        resids, cfg["forecast"]["epsilon_R"], variant=residual_variant
    )
    r_scores = np.array([scorer.score(r) for r in resids])
    return scorer, BenignCalibrator(r_scores.tolist())


def train_node_type(cfg, vocab, node_type_model, parts, device,
                    return_info: bool = False,
                    resume: dict | None = None,
                    best_path: str | None = None):
    """Train the NodeType baseline on benign repr_train with early stopping."""
    train_cfg = cfg["train"]
    tau0 = cfg["model"]["tau0"]
    opt = torch.optim.AdamW(
        node_type_model.parameters(),
        lr=train_cfg["lr"],
        weight_decay=train_cfg["weight_decay"],
    )
    batch_windows = max(1, int(train_cfg.get("batch_windows", 1)))
    best_val = float("inf")
    patience = 0
    best_epoch = 0
    val_history: list[float] = []
    start_epoch = 0
    if resume is not None:
        node_type_model.load_state_dict(resume["node_type"])
        opt.load_state_dict(resume["opt"])
        best_val = float(resume["best_val"])
        patience = int(resume["patience"])
        best_epoch = int(resume["best_epoch"])
        start_epoch = int(resume["epoch"]) + 1
        print(f"[node_type] resuming from epoch {start_epoch} "
              f"(best_val={best_val:.4f})")

    def epoch_pass(wins, train: bool):
        node_type_model.train(train)
        total, count = 0.0, 0
        loader = _window_batches(wins, batch_windows)
        iterator = tqdm(
            loader, desc=f"[node_type] {'train' if train else 'valid'}",
            total=(len(wins) + batch_windows - 1) // batch_windows,
            leave=False,
        )
        for window_batch in iterator:
            for win in window_batch:
                seqs = node_incident_sequences(win)
                batch_nodes = [(seqs[v], v) for v in seqs]
                if not batch_nodes:
                    continue
                loss = node_type_model.loss(
                    batch_nodes, tau0,
                    max_batch_events=int(
                        train_cfg.get("max_batch_events", 0) or 0
                    ),
                )
                if train:
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
                total += float(loss)
                count += 1
        return total / max(1, count)

    for ep in range(start_epoch, train_cfg["epochs"]):
        train_loss = epoch_pass(parts["repr_train"], True)
        with torch.no_grad():
            val_loss = epoch_pass(parts["model_select"], False)
        print(f"[node_type] epoch {ep} train={train_loss:.4f} "
              f"val={val_loss:.4f}")
        val_history.append(float(val_loss))
        if val_loss < best_val - 1e-4:
            best_val = val_loss
            best_epoch = ep
            patience = 0
            if best_path is not None:
                payload = {
                    "node_type": node_type_model.state_dict(),
                    "opt": opt.state_dict(),
                    "epoch": ep,
                    "best_epoch": best_epoch,
                    "best_val": best_val,
                    "patience": patience,
                    "vocab": vocab,
                    "resumable": True,
                }
                payload.update(_rng_payload())
                _save_state(best_path, payload)
        else:
            patience += 1
            if patience >= train_cfg["early_stop_patience"]:
                print("[node_type] early stopping")
                break
    if return_info:
        return best_val, best_epoch, val_history


def _fold_ranges(n: int, K: int) -> list[tuple[int, int]]:
    """K contiguous chronological fold ranges over [0, n)."""
    K = max(1, min(K, n))
    base, rem = divmod(n, K)
    edges = [0]
    for k in range(K):
        edges.append(edges[-1] + base + (1 if k < rem else 0))
    return [(edges[k], edges[k + 1]) for k in range(K)]


def _build_repr_models(cfg, vocab, device):
    """Fresh representation models sharing a fresh encoder (fold-local)."""
    encoder = EventEncoder(vocab, cfg["model"]["embed_dim"],
                           cfg["model"]["n_delta_buckets"]).to(device)
    seq_model = CausalSeqPredictor(
        vocab, encoder, cfg["model"]["seq_gru_hidden"],
        cfg["model"]["n_delta_buckets"], cfg["model"]["dropout"],
    ).to(device)
    graph_model = MaskedGraphPredictor(
        vocab, encoder, cfg["model"]["seq_gru_hidden"],
        cfg["model"]["embed_dim"], cfg["model"]["graph_hidden"],
        cfg["model"]["graph_layers"], cfg["model"]["n_age_buckets"],
        cfg["model"]["n_time_buckets"], cfg["model"]["gamma"],
        cfg["model"]["dropout"],
        cfg["model"].get("graph_agg", "mean"),
        cfg["model"].get("graph_time_origin", "window"),
        bool(cfg["model"].get("graph_setup_reuse", True)),
        bool(cfg["model"].get("graph_edges_incremental", False)),
        bool(cfg["model"].get("graph_edge_aggregation", False)),
        bool(cfg["model"].get("graph_edge_count_aggregation", False)),
        int(cfg["model"].get("context_rarity_budget", 0) or 0),
    ).to(device)
    if bool(cfg["train"].get("compile", False)):
        seq_model = torch.compile(seq_model)
        graph_model = torch.compile(graph_model)
    return seq_model, graph_model


def _build_node_type_model(cfg, vocab, device):
    encoder = EventEncoder(vocab, cfg["model"]["embed_dim"],
                           cfg["model"]["n_delta_buckets"]).to(device)
    return NodeTypeClassifier(
        vocab, encoder, cfg["model"]["seq_gru_hidden"],
        cfg["model"]["dropout"],
    ).to(device)


def train_repr_crossfit(cfg, vocab, parts, device,
                        components: list[str] | None = None,
                        unmasked: bool = False,
                        best_path: str | None = None):
    """Forward-chaining chronological cross-fit for representation models.

    The repr_train + model_select pool is split into K contiguous
    chronological folds. For every usable fold k (k >= 1), a FRESH model is
    trained on all windows before fold k and validated on fold k with the
    same per-epoch early stopping as the default path. The model of the fold
    with the lowest validation loss is kept, so every benign block
    contributes to training or validation across folds (useful when benign
    data is scarce). Falls back to the default single split when fewer than
    two usable folds exist.

    Returns (seq_model, graph_model, info) where info records per-fold
    validation losses, best epochs, and the selected fold.
    """
    pool = list(parts["repr_train"]) + list(parts["model_select"])
    K = int(cfg["data"].get("cross_fit_folds", 5) or 1)
    ranges = _fold_ranges(len(pool), K)
    usable = [(k, lo, hi) for k, (lo, hi) in enumerate(ranges) if lo > 0]
    if not usable:
        print("[cross_fit] no usable folds; falling back to single split")
        seq_model, graph_model = _build_repr_models(cfg, vocab, device)
        train_repr(cfg, vocab, seq_model, graph_model, parts, device,
                   components=components, unmasked=unmasked)
        seq_model.eval()
        graph_model.eval()
        return seq_model, graph_model, {"folds": K, "usable_folds": 0}

    fold_val: dict[int, float] = {}
    fold_epoch: dict[int, int] = {}
    best_k, best_val = None, float("inf")
    best_seq = best_graph = None
    for k, lo, hi in usable:
        set_seed(cfg["seed"])  # fresh, reproducible per-fold initialization
        seq_model, graph_model = _build_repr_models(cfg, vocab, device)
        sub_parts = {
            "repr_train": pool[:lo],
            "model_select": pool[lo:hi],
        }
        val_best, val_epoch, _ = train_repr(
            cfg, vocab, seq_model, graph_model, sub_parts, device,
            components=components, unmasked=unmasked, return_info=True,
        )
        fold_val[k] = float(val_best)
        fold_epoch[k] = int(val_epoch)
        if float(val_best) < best_val:
            best_val = float(val_best)
            best_k = k
            best_seq, best_graph = seq_model, graph_model
    best_seq.eval()
    best_graph.eval()
    info = {
        "folds": K,
        "usable_folds": len(usable),
        "fold_val_loss": fold_val,
        "fold_best_epoch": fold_epoch,
        "selected_fold": best_k,
        "selected_val_loss": float(best_val),
    }
    print(f"[cross_fit] selected fold {best_k} (val={best_val:.4f}); "
          f"folds={fold_val}")
    if best_path is not None:
        # Cross-fit checkpoints are inference-only (not resumable): the
        # selected fold's optimizer/RNG state belongs to its own fold run.
        payload = {
            "seq": best_seq.state_dict(),
            "graph": best_graph.state_dict(),
            "epoch": int(fold_epoch.get(best_k, 0)),
            "best_epoch": int(fold_epoch.get(best_k, 0)),
            "best_val": float(best_val),
            "patience": 0,
            "vocab": vocab,
            "resumable": False,
            "cross_fit": True,
        }
        payload.update(_rng_payload())
        _save_state(best_path, payload)
    return best_seq, best_graph, info


def train_node_type_crossfit(cfg, vocab, parts, device,
                             best_path: str | None = None):
    """Forward-chaining chronological cross-fit for the NodeType baseline."""
    pool = list(parts["repr_train"]) + list(parts["model_select"])
    K = int(cfg["data"].get("cross_fit_folds", 5) or 1)
    ranges = _fold_ranges(len(pool), K)
    usable = [(k, lo, hi) for k, (lo, hi) in enumerate(ranges) if lo > 0]
    if not usable:
        print("[cross_fit] no usable folds; falling back to single split")
        model = _build_node_type_model(cfg, vocab, device)
        train_node_type(cfg, vocab, model, parts, device)
        model.eval()
        return model, {"folds": K, "usable_folds": 0}

    fold_val: dict[int, float] = {}
    best_k, best_val = None, float("inf")
    best_model = None
    for k, lo, hi in usable:
        set_seed(cfg["seed"])
        model = _build_node_type_model(cfg, vocab, device)
        sub_parts = {
            "repr_train": pool[:lo],
            "model_select": pool[lo:hi],
        }
        val_best, _, _ = train_node_type(
            cfg, vocab, model, sub_parts, device, return_info=True,
        )
        fold_val[k] = float(val_best)
        if float(val_best) < best_val:
            best_val = float(val_best)
            best_k = k
            best_model = model
    best_model.eval()
    info = {
        "folds": K,
        "usable_folds": len(usable),
        "fold_val_loss": fold_val,
        "selected_fold": best_k,
        "selected_val_loss": float(best_val),
    }
    if best_path is not None:
        payload = {
            "node_type": best_model.state_dict(),
            "epoch": 0,
            "best_epoch": 0,
            "best_val": float(best_val),
            "patience": 0,
            "vocab": vocab,
            "resumable": False,
            "cross_fit": True,
        }
        payload.update(_rng_payload())
        _save_state(best_path, payload)
    return best_model, info


# --------------------------------------------------------------------------- #
@torch.no_grad()
def online_inference(cfg, vocab, models: dict, variant: str, forecaster,
                     residual_scorer, residual_cal, final_cal, calibrators,
                     theta, test_windows, device, use_cache: bool,
                     max_windows: int | None = None,
                     forecast_mode: str = "trend_gru",
                     cache_policy: str = "layerwise",
                     debug_raw: bool = False,
                     debug_comps: bool = False,
                     warmup_windows: list | None = None,
                     semantic_ref=None, stream: bool = False):
    """Algorithm 1: score each completed window; append history AFTER scoring.

    ``warmup_windows`` (optional) are scored first WITHOUT recording outputs
    so that each entity's state history is populated before the test stream
    begins. This makes the temporal residual (rcal) available from the first
    test window instead of after H_min in-stream windows.
    """
    alpha = cfg["forecast"]["alpha"]
    H = cfg["forecast"]["H"]
    H_min = cfg["forecast"]["H_min"]
    impute_neutral = bool(cfg["forecast"].get("impute_neutral", False))

    history: dict[str, list[NodeState]] = {}
    stored_scores: dict = {}
    pred_context: dict = {}
    raw_scores: dict = {}
    raw_comps: dict = {}
    residual_scores: dict = {}
    base_scores: dict = {}
    z_scores: dict = {}
    b_scores: dict = {}
    cache = None
    if use_cache:
        cache_cls = (
            LayerwiseCache
            if cache_policy == "layerwise"
            else Layer0Cache
            if cache_policy == "layer0"
            else OneHopCache
        )
        cache = cache_cls(cfg["model"]["graph_layers"])
    cfg_id = (
        _model_fingerprint(models["seq"])
        + _model_fingerprint(models["graph"])
        if variant != "node_type"
        else _model_fingerprint(models["node_type"])
    )

    test_iterator = tqdm(
        test_windows if stream else sorted(test_windows, key=lambda w: w.t_end),
        desc="[infer] test",
        leave=False,
    )
    latencies_ms: list[float] = []
    stream_stats = {
        "n_windows": 0,
        "n_events": 0,
        "hosts": set(),
        "t_min": None,
        "t_max": None,
    }
    training_peak_gpu_mb = None
    semantic_acc = CumulativeSemantics() if semantic_ref is not None else None
    gate_components = variant_components(variant, cfg)
    graph_gate_idx = [
        i for i, name in enumerate(gate_components)
        if name == "graph" or name in SEMANTIC_COMPONENTS
        or name in SEMANTIC_CUMULATIVE
    ]
    seq_gate_idx = [
        i for i, name in enumerate(gate_components)
        if name not in {
            "graph", *SEMANTIC_COMPONENTS, *SEMANTIC_CUMULATIVE
        }
    ]

    def step(win, record: bool, track_latency: bool = True) -> None:
        t0 = time.perf_counter()
        cur_degree = defaultdict(set)
        ctx_degree = defaultdict(set)
        cur_events_by_node = defaultdict(int)
        ctx_events_by_node = defaultdict(int)
        entity_type = {}
        for e in win.cur_events:
            cur_degree[e.src].add(e.dst)
            cur_degree[e.dst].add(e.src)
            cur_events_by_node[e.src] += 1
            cur_events_by_node[e.dst] += 1
            entity_type.setdefault(e.src, e.src_type)
            entity_type.setdefault(e.dst, e.dst_type)
        for e in win.ctx_events:
            ctx_degree[e.src].add(e.dst)
            ctx_degree[e.dst].add(e.src)
            ctx_events_by_node[e.src] += 1
            ctx_events_by_node[e.dst] += 1
            entity_type.setdefault(e.src, e.src_type)
            entity_type.setdefault(e.dst, e.dst_type)
        res = score_window(cfg, vocab, models, variant, win, calibrators,
                           device, cache=cache, cfg_id=cfg_id,
                           window_idx=win.idx, semantic_ref=semantic_ref,
                           semantic_acc=semantic_acc)
        hosts = _host_map(win)
        pending_states = {}
        for v, (raw, st) in res.items():
            if debug_comps and record:
                key_tmp = (win.idx, hosts.get(v, "<UNK>"), v)
                raw_comps[key_tmp] = dict(raw)
            if st is None:
                continue
            hist = history.get(v, [])
            eligible = len(hist) >= H_min and residual_scorer is not None
            rcal = None
            if eligible:
                with PROF("window.forecast"):
                    if forecast_mode == "current_state":
                        vecs, gaps, cur_gap = build_history_tensor_with_current(
                            hist, st, H)
                    else:
                        vecs, gaps, cur_gap = build_history_tensor(
                            hist, win.t_end, H)
                    hv = torch.tensor(vecs, dtype=torch.float32,
                                      device=device).unsqueeze(0)
                    g = torch.tensor(gaps, dtype=torch.float32,
                                     device=device).unsqueeze(0)
                    cg = torch.tensor(cur_gap, dtype=torch.float32,
                                      device=device)
                    pred = forecaster(hv, g, cg).squeeze(0).cpu().numpy()
                    r = st.vec - pred
                    rcal = residual_cal(residual_scorer.score(r))
            if record:
                fscore = final_score(
                    st.base, rcal, alpha, eligible,
                    impute_neutral=impute_neutral,
                )
                raw_scores[st.key] = fscore
                residual_scores[st.key] = rcal
                base_scores[st.key] = float(st.base)
                z_scores[st.key] = [float(x) for x in st.z]
                b_scores[st.key] = [float(x) for x in st.b]
                fscore = final_cal(fscore)
                stored_scores[st.key] = fscore
                pred_context[st.key] = {
                    "t_end": win.t_end, "host": st.key[1], "entity": v,
                    "window_idx": win.idx,
                    "q_degree_current": float(len(cur_degree[v])),
                    "q_degree_context": float(
                        len(cur_degree[v] | ctx_degree[v])
                    ),
                    "q_events_current": float(cur_events_by_node[v]),
                    "q_events_context": float(ctx_events_by_node[v]),
                    "q_history_windows": float(len(hist)),
                    "q_active_nodes": float(len(win.eval_nodes)),
                    "q_graph_avail": float(
                        np.mean(st.b[graph_gate_idx])
                        if graph_gate_idx else 0.0
                    ),
                    "q_seq_avail": float(
                        np.mean(st.b[seq_gate_idx])
                        if seq_gate_idx else 0.0
                    ),
                    "q_forecast_avail": float(rcal is not None),
                    "q_cold_start": float(len(hist) < H_min),
                    "q_context_truncated": float(
                        bool(cfg["windows"].get("max_context_events"))
                        and len(win.ctx_events)
                        >= int(cfg["windows"]["max_context_events"])
                    ),
                    "q_entity_type": entity_type.get(v, "<UNK>"),
                }
            pending_states[v] = st
        if track_latency:
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        for v, st in pending_states.items():
            history.setdefault(v, []).append(st)
            if len(history[v]) > H:
                history[v] = history[v][-H:]
        if cache:
            cache.evict(win.idx)

    if warmup_windows:
        for win in sorted(warmup_windows, key=lambda w: w.t_end):
            step(win, record=False, track_latency=False)
            win.ctx_events.clear()

    # The staged profile describes the online scoring path, so drop everything
    # accumulated during training/calibration before the measured windows.
    if PROF.enabled:
        PROF.reset()

    # Measure inference-only memory, not the training/calibration peak.
    if torch.cuda.is_available():
        training_peak_gpu_mb = torch.cuda.max_memory_allocated() / 1e6
        torch.cuda.reset_peak_memory_stats()

    for win_idx, win in enumerate(test_iterator):
        if max_windows is not None and win_idx >= max_windows:
            break
        stream_stats["n_windows"] += 1
        stream_stats["n_events"] += (
            win.raw_cur_n or len(win.cur_events))
        stream_stats["hosts"].update(win.hosts())
        stream_stats["t_min"] = (
            win.t_start if stream_stats["t_min"] is None
            else min(stream_stats["t_min"], win.t_start)
        )
        stream_stats["t_max"] = (
            win.t_end if stream_stats["t_max"] is None
            else max(stream_stats["t_max"], win.t_end)
        )
        if win_idx % 50 == 0:
            try:
                import psutil
                rss_gb = psutil.Process(os.getpid()).memory_info().rss / 1e9
            except Exception:
                rss_gb = -1.0
            gpu_mb = (
                torch.cuda.memory_allocated() / 1e6
                if torch.cuda.is_available() else 0.0
            )
            print(
                f"[stream] win={win_idx} hist_entities={len(history)} "
                f"hist_states={sum(len(v) for v in history.values())} "
                f"pred_ctx={len(pred_context)} gpu_alloc={gpu_mb:.0f}MB "
                f"rss={rss_gb:.1f}GB"
            )
        step(win, record=True)
        # Keep peak memory bounded by one context graph instead of the whole
        # test stream.  cur_events are retained for count_events().
        win.ctx_events.clear()
        win.raw_cur_events.clear()
    cache_stats = cache.hit_rates() if cache else {}
    if cache:
        cache_stats["recomputed"] = cache.stats["recomputed"]
        cache_stats["signature_time"] = cache.stats["signature_time"]
        for ell in range(cache.n_layers + 1):
            cache_stats[f"L{ell}_hits"] = cache.stats[f"L{ell}_hit"]
            cache_stats[f"L{ell}_total"] = cache.stats[f"L{ell}_total"]
    return (
        stored_scores, pred_context, cache_stats, latencies_ms,
        raw_scores, raw_comps, residual_scores,
        base_scores, z_scores, b_scores, stream_stats,
    )


# --------------------------------------------------------------------------- #
def _normalize_uuid(value) -> str:
    return str(value).strip().upper()


def _load_labels_from_malicious_ids(cfg, pred_context) -> tuple[dict, list]:
    """Build node-window labels from Cadets' native UUID-list format."""
    label_path = cfg["data"].get("label_path") or os.path.join(
        cfg["data"]["raw_dir"],
        f"{cfg['data']['dataset']}_labels.json",
    )
    with open(label_path, "r", encoding="utf-8") as fh:
        values = json.load(fh)
    malicious = {
        _normalize_uuid(value)
        for value in values
        if _normalize_uuid(value)
    }

    stages = []
    stages_path = cfg["data"].get("attack_stages_path")
    if stages_path and os.path.exists(stages_path):
        with open(stages_path, "r", encoding="utf-8") as fh:
            raw_stages = json.load(fh)
        stages = [
            {
                "id": str(s["id"]),
                "start_ns": int(s["start_ns"]),
                "end_ns": int(s["end_ns"]),
            }
            for s in raw_stages
        ]
        # A per-stream run cannot recover stages outside its tested time
        # span. Counting those stages in the denominator makes the maximum
        # attainable recall 1/n_global_stages rather than 1.0.
        pred_ts = [
            int(ctx.get("t_end", 0.0) * 1e9)
            for ctx in pred_context.values()
            if ctx.get("t_end") is not None
        ]
        if pred_ts:
            test_start, test_end = min(pred_ts), max(pred_ts)
            stages = [
                s for s in stages
                if s["end_ns"] >= test_start and s["start_ns"] <= test_end
            ]

    stage_nodes = {s["id"]: set() for s in stages}
    label_map = {}
    for key, ctx in pred_context.items():
        entity = _normalize_uuid(ctx.get("entity", ""))
        if entity not in malicious:
            continue
        ts_ns = int(ctx.get("t_end", 0.0) * 1e9)
        if not stages or any(
            s["start_ns"] <= ts_ns <= s["end_ns"]
            for s in stages
        ):
            label_map[key] = 1
        for s in stages:
            if s["start_ns"] <= ts_ns <= s["end_ns"]:
                stage_nodes[s["id"]].add(entity)

    label_stages = [
        {
            "stage_id": s["id"],
            "nodes": sorted(stage_nodes[s["id"]]),
            "t_first_event": s["start_ns"] / 1e9,
            "t_start": s["start_ns"] / 1e9,
            "t_end": s["end_ns"] / 1e9,
            "host": cfg["data"]["dataset"],
        }
        for s in stages
    ]
    return label_map, label_stages


def load_labels(cfg, pred_context: dict | None = None) -> tuple[dict, list]:
    """Load ground-truth labels. Called ONLY at final evaluation."""
    ds = cfg["data"]["dataset"]
    path = cfg["data"].get("label_path") or os.path.join(
        cfg["data"]["raw_dir"], f"{ds}_labels.json")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Ground-truth label file not found: {path}\n"
            f"Provide node-window labels reconstructed per Section 3. "
            f"Labels are loaded ONLY at evaluation time.")
    with open(path, "r", encoding="utf-8") as fh:
        d = json.load(fh)
    if isinstance(d, list):
        if pred_context is None:
            raise ValueError(
                "UUID-list labels require pred_context to build node-windows."
            )
        return _load_labels_from_malicious_ids(cfg, pred_context)
    if not isinstance(d, dict) or "node_windows" not in d:
        raise ValueError(
            f"Unsupported label format in {path}. Expected a UUID list or "
            "a dict with 'node_windows'."
        )
    label_map = {}
    for k, val in d.get("node_windows", {}).items():
        parts = k.split("|")
        key = (int(parts[0]), parts[1], parts[2])
        label_map[key] = int(val)
    stages = []
    for s in d.get("stages", []):
        stages.append({
            "stage_id": s["stage_id"], "nodes": set(s["nodes"]),
            "t_first_event": float(s["t_first_event"]),
            "t_start": float(s.get("t_start", s["t_first_event"])),
            "t_end": float(s.get("t_end", float("inf"))),
            "host": s.get("host", "<UNK>")})
    return label_map, stages


def estimate_host_hours(test_windows) -> float:
    hosts = set()
    tmin, tmax = float("inf"), float("-inf")
    for w in test_windows:
        hosts |= w.hosts()
        tmin = min(tmin, w.t_start)
        tmax = max(tmax, w.t_end)
    span_hours = max(1e-9, (tmax - tmin) / 3600.0)
    return max(1, len(hosts)) * span_hours


def count_events(windows) -> int:
    return sum((w.raw_cur_n or len(w.cur_events)) for w in windows)


CHECKPOINT_VERSION = 1


def _save_state(path, payload: dict) -> None:
    torch.save(payload, path)


def _load_state(path):
    return torch.load(path, map_location="cpu", weights_only=False)


def _calibrator_from_state(state: dict) -> BenignCalibrator:
    cal = BenignCalibrator([])
    cal.sorted = list(state["sorted"])
    cal.N = int(state.get("N", len(cal.sorted)))
    return cal


def _rng_payload() -> dict:
    """Snapshot RNG states so resume-training reproduces the trajectory."""
    payload = {
        "rng_state": torch.get_rng_state(),
        "np_rng": np.random.get_state(),
        "py_rng": random.getstate(),
    }
    if torch.cuda.is_available():
        payload["cuda_rng"] = torch.cuda.get_rng_state_all()
    return payload


def _restore_rng(payload: dict) -> None:
    if "py_rng" in payload:
        random.setstate(payload["py_rng"])
    if "np_rng" in payload:
        np.random.set_state(payload["np_rng"])
    if "rng_state" in payload:
        torch.set_rng_state(payload["rng_state"])
    if "cuda_rng" in payload and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(payload["cuda_rng"])


def build_checkpoint_payload(cfg, vocab, models, forecaster, calibrators,
                             residual_scorer, residual_cal, final_cal, theta,
                             variant, forecast_mode, residual_variant,
                             include_mask) -> dict:
    """Full pipeline state needed to run inference+eval without retraining."""
    def cal_state(cal):
        return {"sorted": cal.sorted, "N": cal.N}

    payload = {
        "format_version": CHECKPOINT_VERSION,
        "seed": cfg["seed"],
        "variant": variant,
        "forecast": forecast_mode,
        # Selected on the benign calibration partition (>= the configured
        # default when `forecast.alpha_selection` is enabled), so a resumed
        # run must reuse it rather than the config value.
        "alpha": float(cfg["forecast"]["alpha"]),
        "impute_neutral": bool(cfg["forecast"].get("impute_neutral", False)),
        "residual": residual_variant,
        "include_mask": bool(include_mask),
        "vocab": vocab,
        "models": {name: model.state_dict() for name, model in models.items()},
        "forecaster": (
            forecaster.state_dict() if forecaster is not None else None
        ),
        "calibrators": {
            comp: cal_state(cal) for comp, cal in calibrators.items()
        },
        "final_cal": cal_state(final_cal),
        "theta": float(theta),
    }
    if residual_scorer is not None:
        payload["residual_scorer"] = {
            "mu": residual_scorer.mu,
            "cov_inv": residual_scorer.cov_inv,
            "variant": residual_scorer.variant,
        }
        payload["residual_cal"] = cal_state(residual_cal)
    else:
        payload["residual_scorer"] = None
        payload["residual_cal"] = None
    return payload


def restore_checkpoint(cfg, payload: dict, device):
    """Rebuild vocab/models/calibration artifacts from a saved checkpoint."""
    vocab = payload["vocab"]
    variant = payload["variant"]
    encoder = EventEncoder(vocab, cfg["model"]["embed_dim"],
                           cfg["model"]["n_delta_buckets"]).to(device)
    if variant == "node_type":
        models = {"node_type": NodeTypeClassifier(
            vocab, encoder, cfg["model"]["seq_gru_hidden"],
            cfg["model"]["dropout"],
        ).to(device)}
        models["node_type"].load_state_dict(payload["models"]["node_type"])
        models["node_type"].eval()
    else:
        models = {
            "seq": CausalSeqPredictor(
                vocab, encoder, cfg["model"]["seq_gru_hidden"],
                cfg["model"]["n_delta_buckets"], cfg["model"]["dropout"],
            ).to(device),
            "graph": MaskedGraphPredictor(
                vocab, encoder, cfg["model"]["seq_gru_hidden"],
                cfg["model"]["embed_dim"], cfg["model"]["graph_hidden"],
                cfg["model"]["graph_layers"], cfg["model"]["n_age_buckets"],
                cfg["model"]["n_time_buckets"], cfg["model"]["gamma"],
                cfg["model"]["dropout"],
                cfg["model"].get("graph_agg", "mean"),
                cfg["model"].get("graph_time_origin", "window"),
                bool(cfg["model"].get("graph_setup_reuse", True)),
                bool(cfg["model"].get("graph_edges_incremental", False)),
                bool(cfg["model"].get("graph_edge_aggregation", False)),
                bool(cfg["model"].get("graph_edge_count_aggregation", False)),
                int(cfg["model"].get("context_rarity_budget", 0) or 0),
            ).to(device),
        }
        models["seq"].load_state_dict(payload["models"]["seq"])
        models["graph"].load_state_dict(payload["models"]["graph"])
        models["seq"].eval()
        models["graph"].eval()
    forecast_mode = payload["forecast"]
    include_mask = bool(payload["include_mask"])
    forecaster = None
    if payload["forecaster"] is not None:
        state_dim = len(variant_components(variant, cfg)) * (
            2 if include_mask else 1
        )
        forecaster_cls = FORECASTERS.get(forecast_mode) or FORECASTERS[
            "trend_gru"
        ]
        hidden = (
            0 if forecast_mode == "moving_average"
            else cfg["model"]["trend_gru_hidden"]
        )
        forecaster = forecaster_cls(state_dim, hidden).to(device)
        forecaster.load_state_dict(payload["forecaster"])
        forecaster.eval()
    calibrators = {
        comp: _calibrator_from_state(state)
        for comp, state in payload["calibrators"].items()
    }
    residual_scorer = None
    residual_cal = None
    if payload.get("residual_scorer") is not None:
        rs = payload["residual_scorer"]
        residual_scorer = ResidualScorer(
            mu=rs["mu"], cov_inv=rs["cov_inv"], variant=rs["variant"]
        )
        residual_cal = _calibrator_from_state(payload["residual_cal"])
    final_cal = _calibrator_from_state(payload["final_cal"])
    theta = float(payload["theta"])
    return (
        vocab, models, forecaster, calibrators, residual_scorer,
        residual_cal, final_cal, theta,
    )


def _fit_final_calibration(cfg, forecaster, residual_scorer, residual_cal,
                           sc_states: dict[str, list[NodeState]], device,
                           forecast_mode: str):
    """Fit Cal_D over benign final scores and derive theta (step 6)."""
    tmp_hist: dict[str, list[NodeState]] = {}
    alpha = float(cfg["forecast"]["alpha"])
    H, H_min = cfg["forecast"]["H"], cfg["forecast"]["H_min"]
    impute_neutral = bool(cfg["forecast"].get("impute_neutral", False))
    # (base, rcal, eligible) triples for the benign calibration partition,
    # kept so the mixing weight can be chosen on benign data only.
    rows: list[tuple[float, float | None, bool]] = []
    for v, states in sorted(sc_states.items()):
        for st in states:
            hist = tmp_hist.get(v, [])
            eligible = len(hist) >= H_min and residual_scorer is not None
            rcal = None
            if eligible:
                if forecast_mode == "current_state":
                    vecs, gaps, cur_gap = (
                        build_history_tensor_with_current(hist, st, H)
                    )
                else:
                    vecs, gaps, cur_gap = build_history_tensor(
                        hist, st.t_end, H)
                hv = torch.tensor(vecs, dtype=torch.float32,
                                  device=device).unsqueeze(0)
                g = torch.tensor(gaps, dtype=torch.float32,
                                 device=device).unsqueeze(0)
                cg = torch.tensor(cur_gap, dtype=torch.float32,
                                  device=device)
                with torch.no_grad():
                    pred = forecaster(hv, g, cg).squeeze(0).cpu().numpy()
                rcal = residual_cal(residual_scorer.score(st.vec - pred))
            rows.append((float(st.base), rcal, bool(eligible)))
            tmp_hist.setdefault(v, []).append(st)

    def _evaluate(a: float) -> tuple[BenignCalibrator, float, float, float]:
        """Fit Cal_D and both thresholds at weight `a`, plus the eligible FPR.

        The ECDF calibrator saturates at 1.0 above the largest benign score, so
        the *raw* threshold is the one that keeps the ordering intact. Both are
        returned; ``_rank_by(cfg)`` picks which one the run uses.
        """
        finals = [
            final_score(b, r, a, e, impute_neutral=impute_neutral)
            for b, r, e in rows
        ]
        cal = BenignCalibrator(finals)
        cal_vals = np.array([cal(x) for x in finals])
        th_cal = calibrate_threshold(cal_vals, cfg["eval"]["eta"])
        th_raw = calibrate_threshold(finals, cfg["eval"]["eta"])
        elig_mask = np.array([e for _b, _r, e in rows], dtype=bool)
        elig_fpr = (
            float((cal_vals[elig_mask] > th_cal).mean())
            if elig_mask.any() else float("nan")
        )
        return cal, th_cal, th_raw, elig_fpr

    mode = str(cfg["forecast"].get("alpha_selection", "fixed"))
    if mode == "benign_subpop":
        # Label-free selection: the residual may not push the eligible benign
        # subpopulation's false-alarm rate above the target eta. Pick the
        # weight closest to the configured default that satisfies it.
        target = float(cfg["eval"]["eta"])
        grid = [round(0.05 * i, 2) for i in range(21)]
        admissible = []
        for a in grid:
            _cal, _th, _th_raw, fpr = _evaluate(a)
            if not np.isnan(fpr) and fpr <= max(target, 1e-9):
                admissible.append(a)
        default = float(cfg["forecast"]["alpha"])
        chosen = (
            min(admissible, key=lambda a: abs(a - default))
            if admissible else 1.0
        )
        print(f"[alpha] benign_subpop selection: chosen alpha={chosen} "
              f"(default {default}, admissible {admissible})")
        alpha = chosen

    final_cal, theta_cal, theta_raw, elig_fpr = _evaluate(alpha)
    rank_by = _rank_by(cfg)
    theta = theta_raw if rank_by == "raw" else theta_cal
    print(f"threshold theta={theta:.6f} (eta={cfg['eval']['eta']}, "
          f"alpha={alpha}, rank_by={rank_by}, "
          f"theta_cal={theta_cal:.6f}, theta_raw={theta_raw:.6f}, "
          f"eligible benign FPR={elig_fpr:.5f})")
    return final_cal, theta, alpha


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description="FLASH-RT pipeline")
    ap.add_argument("--config", default="configs/base.yaml")
    ap.add_argument("--seed", type=int, default=None,
                    help="paper seeds: 17 29 41 53 67")
    ap.add_argument("--dataset", default=None)
    ap.add_argument("--variant", choices=VARIANTS, default=None,
                    help="Table 3 controlled variant (default: flashrt)")
    ap.add_argument("--forecast", choices=FORECAST_MODES, default=None,
                    help="Table 4 forecaster (default depends on variant)")
    ap.add_argument("--residual", choices=RESIDUAL_VARIANTS, default=None,
                    help="Table 4 residual variant")
    ap.add_argument("--no-mask-state", action="store_true",
                    help="No-Mask-State control: state = z without indicators")
    ap.add_argument("--no-semantic", action="store_true",
                    help="Disable the optional semantic/cumulative state block")
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--profile-stages", default=None,
                    help="accumulate per-stage wall-clock seconds for the "
                         "online scoring path and write them to this JSON path")
    ap.add_argument("--dump-components", default=None,
                    help="write the benign partitions' component vectors "
                         "(z, b, A^base) to this parquet path for offline "
                         "label-free combination fitting")
    ap.add_argument("--dump-raw-benign", default=None,
                    help="write raw benign component values to this parquet "
                         "(for calibration-repair comparisons)")
    ap.add_argument("--dump-benign-evidence", default=None,
                    help="write benign-calibration z/b/rcal expert evidence "
                         "to this parquet using the frozen forecast pipeline")
    ap.add_argument("--benign-evidence-only", action="store_true",
                    help="exit after dumping benign expert evidence")
    ap.add_argument("--dump-raw-test", default=None,
                    help="write raw test component values to this parquet "
                         "(requires FLASHRT_DEBUG_COMPONENTS=1)")
    ap.add_argument("--cache-policy",
                    choices=("layerwise", "onehop", "layer0", "none"),
                    default="none",
                    help="layerwise (recursive gating), onehop (stale "
                         "control), layer0 (L0 only, fastest cached), "
                         "none (no caching; default)")
    ap.add_argument("--test-window-offset", type=int, default=None,
                    help="override config test_window_offset (debugging)")
    ap.add_argument("--limit-test-windows", type=int, default=None,
                    help="override config limit_test_windows (debugging)")
    ap.add_argument("--limit-benign-windows", type=int, default=None,
                    help="override config limit_benign_windows for "
                         "memory-constrained runs")
    ap.add_argument("--no-epoch-probe", action="store_true",
                    help="disable the diagnostic per-epoch test probe; this "
                         "does not affect training or model selection")
    ap.add_argument("--two-phase-benign", action="store_true",
                    help="materialize only the representation split during "
                         "training, then load the calibration split after "
                         "freeing it; preserves all configured benign windows")
    ap.add_argument("--output-dir", default=None,
                    help="override the configured output directory")
    ap.add_argument("--run-name", default=None,
                    help="override the final per-run output subdirectory")
    ap.add_argument("--stream-test", action="store_true",
                    help="stream test windows instead of materializing the "
                         "whole test stream (bounded memory)")
    ap.add_argument("--save-model", action="store_true",
                    help="save best-epoch weights during training and a full "
                         "inference checkpoint at the end")
    ap.add_argument("--warmup", action="store_true",
                    help="prime entity state history from the benign windows "
                         "before test inference (deployment-style warm start)")
    ap.add_argument("--resume", default=None,
                    help="load a saved checkpoint.pt and run inference + "
                         "evaluation without retraining")
    ap.add_argument("--recalibrate", action="store_true",
                    help="after --resume, refit final calibration + theta on "
                         "benign score_cal with current base_weights")
    ap.add_argument("--recalibrate-trend", action="store_true",
                    help="after --resume, retrain forecaster + residual "
                         "stats + final calibration on the benign "
                         "partitions (for forecast/residual ablations)")
    ap.add_argument("--resume-train", default=None,
                    help="continue representation training from a saved "
                         "repr_best.pt checkpoint")
    ap.add_argument("--eval-only", default=None,
                    help="load a repr_best.pt / checkpoint.pt, skip "
                         "representation training entirely and go straight to "
                         "calibration + scoring. Use for latency curves, "
                         "threshold sweeps and any experiment that changes how "
                         "a fixed model is scored rather than what it learned.")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.seed is not None:
        cfg["seed"] = args.seed
    if args.dataset:
        cfg["data"]["dataset"] = args.dataset
    if args.test_window_offset is not None:
        cfg["data"]["test_window_offset"] = args.test_window_offset
    if args.limit_test_windows is not None:
        cfg["data"]["limit_test_windows"] = args.limit_test_windows
    if args.limit_benign_windows is not None:
        cfg["data"]["limit_benign_windows"] = args.limit_benign_windows
    if args.no_epoch_probe:
        cfg.setdefault("train", {})["epoch_test_probe"] = 0
    if args.output_dir:
        cfg.setdefault("output", {})["dir"] = args.output_dir
    if args.no_semantic:
        cfg.setdefault("model", {})["semantic_components"] = False
        cfg["model"]["semantic_cumulative"] = False
    variant = args.variant or cfg.get("experiment", {}).get(
        "variant", "flashrt"
    )
    if args.profile_stages:
        PROF.enabled = True
        print("[profile] per-stage timing enabled")
    if variant not in VARIANTS:
        raise ValueError(f"Unknown variant '{variant}'.")
    forecast_mode = (
        args.forecast
        or cfg.get("experiment", {}).get("forecast")
        or default_forecast(variant)
    )
    if forecast_mode not in FORECAST_MODES:
        raise ValueError(f"Unknown forecast mode '{forecast_mode}'.")
    if variant == "node_type" and forecast_mode != "none":
        print(f"[variant] node_type forces forecast=none "
              f"(was {forecast_mode})")
        forecast_mode = "none"
    residual_variant = (
        args.residual
        or cfg.get("experiment", {}).get("residual", "mahalanobis")
    )
    if residual_variant not in RESIDUAL_VARIANTS:
        raise ValueError(f"Unknown residual variant '{residual_variant}'.")
    include_mask = (
        not args.no_mask_state
        and bool(cfg.get("state", {}).get("include_mask", True))
    )
    cfg.setdefault("state", {})["include_mask"] = include_mask
    cache_policy = args.cache_policy
    print(
        f"variant={variant} forecast={forecast_mode} "
        f"residual={residual_variant} include_mask={include_mask} "
        f"cache_policy={cache_policy}"
    )
    default_exp = (
        variant == "flashrt"
        and forecast_mode == "trend_gru"
        and residual_variant == "mahalanobis"
        and include_mask
        and cache_policy == "none"
    )
    if default_exp:
        exp_tag = ""
    else:
        extra = []
        if forecast_mode != "trend_gru":
            extra.append(f"f{forecast_mode}")
        if residual_variant != "mahalanobis":
            extra.append(f"r{residual_variant}")
        if not include_mask:
            extra.append("nomask")
        if args.no_semantic:
            extra.append("v4ctrl")
        if cache_policy != "none":
            extra.append(f"cache{cache_policy}")
        exp_tag = "_" + "_".join([variant] + extra)
    out_dir = Path(cfg["output"]["dir"]) / (
        args.run_name or
        f"{cfg['data']['dataset']}_seed{cfg['seed']}{exp_tag}"
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    save_model = args.save_model
    checkpoints_dir = out_dir / "checkpoints" if save_model else None
    if save_model:
        checkpoints_dir.mkdir(parents=True, exist_ok=True)
    best_path = str(checkpoints_dir / "repr_best.pt") if save_model else None
    set_seed(cfg["seed"])
    # Deterministic kernels keep the whole pipeline reproducible;
    # scatter/GRU/Linear all support it. warn_only keeps exotic ops from
    # hard-failing.
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    device = get_device(cfg["train"]["device"])
    print(f"device={device} seed={cfg['seed']} dataset={cfg['data']['dataset']}")

    # 1-2. parse + windowize (benign first; the test stream is materialized
    # after training so the two multi-day corpora never peak together).
    #
    # On the largest stream, retaining every benign window's 1-hour context
    # list plus the training graph temporaries exceeds RAM. In two-phase mode
    # only repr_train + model_select are loaded for training. The exact same
    # remaining windows are loaded for calibration after the training split is
    # released. This changes peak memory, not the configured window protocol.
    full_benign_limit = int(
        cfg["data"].get("limit_benign_windows", 0) or 0
    )
    split_order = (
        "repr_train", "model_select", "comp_cal",
        "trend_train", "residual_ref", "score_cal",
    )
    split_counts = (
        chronological_split_counts(
            full_benign_limit, cfg["data"]["splits"]
        )
        if full_benign_limit else None
    )
    two_phase_benign = bool(
        args.two_phase_benign
        and full_benign_limit
        and not args.warmup
        and not args.resume
        and not args.eval_only
    )
    train_benign_count = 0
    if two_phase_benign:
        train_benign_count = (
            split_counts["repr_train"] + split_counts["model_select"]
        )
        benign_windows = []
        parts = {
            "repr_train": ReplayableWindowRange(
                cfg, 0, split_counts["repr_train"]
            ),
            "model_select": ReplayableWindowRange(
                cfg, split_counts["repr_train"],
                split_counts["model_select"],
            ),
            "comp_cal": [],
            "trend_train": [],
            "residual_ref": [],
            "score_cal": [],
        }
        print(
            f"[two-phase] streaming {train_benign_count} representation "
            f"windows; {full_benign_limit - train_benign_count} calibration "
            "windows deferred"
        )
    else:
        benign_windows, _ = materialize_windows(cfg, benign_only=True)
        parts = chronological_split(
            benign_windows, cfg["data"]["splits"]
        )

    # Cross-member validation: when data.val_path is set, model_select comes
    # from a DIFFERENT member's benign stream, so early stopping measures
    # cross-member generalization instead of same-member fit. Set
    # splits.model_select: 0.0 so the benign pool is not double-consumed.
    val_path = cfg["data"].get("val_path")
    if val_path:
        wz_v = Windowizer(
            cfg["windows"]["L_w"], cfg["windows"]["L_g"],
            cfg["windows"]["max_live_windows"],
            max_context_events=int(
                cfg["windows"].get("max_context_events", 0) or 0
            ),
            aggregate_events=bool(
                cfg["windows"].get("aggregate_events", False)),
            max_unique_events=int(
                cfg["windows"].get("max_unique_events", 20000) or 0),
        )
        val_windows = list(wz_v.process(stream_events(
            cfg["data"]["dataset"], val_path,
            cfg["data"].get("val_index_path"),
            data_format=cfg["data"].get("format", ""),
        )))
        val_limit = int(cfg["data"].get("limit_val_windows", 0) or 0)
        if val_limit:
            val_windows = val_windows[:val_limit]
        parts["model_select"] = val_windows
        print(f"[val] cross-member validation stream: "
              f"{len(val_windows)} windows ({val_path})")

    # Label-free benign reference for the semantic components: path-class and
    # exec-image frequencies over the benign partitions only. The semantic
    # components are only computed when the variant asks for them.
    semantic_ref = None
    if bool(cfg["model"].get("semantic_components", False)):
        semantic_names = (
            ("repr_train", "model_select")
            if two_phase_benign else tuple(split_order)
        )
        semantic_ref = build_semantic_ref(
            [w for name in semantic_names
             for w in parts.get(name, [])]
        )
        print(f"[semantic] benign reference: {semantic_ref.total:,} path "
              f"events over {len(semantic_ref.classes)} classes, "
              f"{semantic_ref.total_exec:,} exec events")

    cross_info = None
    resumed = False
    if args.resume:
        payload = _load_state(args.resume)
        if "alpha" in payload:
            cfg["forecast"]["alpha"] = float(payload["alpha"])
        if "impute_neutral" in payload:
            cfg["forecast"]["impute_neutral"] = bool(payload["impute_neutral"])
        if payload.get("format_version", 1) != CHECKPOINT_VERSION:
            print(f"[resume] warning: checkpoint format version "
                  f"{payload.get('format_version')} != {CHECKPOINT_VERSION}")
        if payload.get("variant") != variant:
            print(f"[resume] warning: checkpoint variant "
                  f"'{payload.get('variant')}' != current '{variant}'")
        (vocab, models, forecaster, calibrators, residual_scorer,
         residual_cal, final_cal, theta) = restore_checkpoint(
            cfg, payload, device)
        resumed = True
        print(f"[resume] loaded {args.resume}; skipping training/calibration")
    else:
        resume_train_payload = None
        _ckpt = args.eval_only or args.resume_train
        if _ckpt:
            resume_train_payload = _load_state(_ckpt)
            if not resume_train_payload.get("resumable", True):
                raise SystemExit(
                    "checkpoint is not resumable (cross-fit checkpoints are "
                    "inference-only; use --resume)"
                )
            vocab = resume_train_payload["vocab"]
            _tag = "eval-only" if args.eval_only else "resume-train"
            print(f"[{_tag}] {_ckpt} (saved epoch "
                  f"{resume_train_payload.get('epoch')})")
        else:
            # 3. vocab from benign repr_train ONLY
            vocab = Vocab()
            deltas, ages = [], []
            for win in parts["repr_train"]:
                vocab.build_from_events(win.cur_events)
            vocab.finalize_freqs()   # benign type/relation rarity tables
            for win in parts["repr_train"]:
                seqs = node_incident_sequences(win)
                for seq in seqs.values():
                    prev = None
                    for ev in seq:
                        deltas.append(norm_delta(prev, ev.timestamp,
                                                 cfg["model"]["tau0"]))
                        prev = ev.timestamp
                for ev in win.cur_events:
                    ages.append(max(0.0, win.t_end - ev.timestamp))
            vocab.fit_buckets(deltas, ages,
                              cfg["model"]["n_time_buckets"],
                              cfg["model"]["n_delta_buckets"])
            vocab.freeze()

        # 4. build models + train representation (variant-aware)
        encoder = EventEncoder(vocab, cfg["model"]["embed_dim"],
                               cfg["model"]["n_delta_buckets"]).to(device)
        cross_fit = bool(cfg["data"].get("cross_fit", False))
        if variant == "node_type":
            if cross_fit:
                if resume_train_payload is not None:
                    raise SystemExit(
                        "[resume-train] is not supported with cross_fit"
                    )
                nt_model, cross_info = train_node_type_crossfit(
                    cfg, vocab, parts, device, best_path=best_path)
                models = {"node_type": nt_model}
            else:
                models = {
                    "node_type": NodeTypeClassifier(
                        vocab, encoder, cfg["model"]["seq_gru_hidden"],
                        cfg["model"]["dropout"],
                    ).to(device),
                }
                if resume_train_payload is not None:
                    _restore_rng(resume_train_payload)
                train_node_type(
                    cfg, vocab, models["node_type"], parts, device,
                    resume=resume_train_payload, best_path=best_path,
                )
                models["node_type"].eval()
        else:
            if cross_fit:
                if resume_train_payload is not None:
                    raise SystemExit(
                        "[resume-train] is not supported with cross_fit"
                    )
                seq_model, graph_model, cross_info = train_repr_crossfit(
                    cfg, vocab, parts, device,
                    components=variant_components(variant, cfg),
                    unmasked=(variant == "unmasked_graph"),
                    best_path=best_path,
                )
                models = {"seq": seq_model, "graph": graph_model}
            else:
                models = {
                    "seq": CausalSeqPredictor(
                        vocab, encoder, cfg["model"]["seq_gru_hidden"],
                        cfg["model"]["n_delta_buckets"],
                        cfg["model"]["dropout"],
                    ).to(device),
                    "graph": MaskedGraphPredictor(
                        vocab, encoder, cfg["model"]["seq_gru_hidden"],
                        cfg["model"]["embed_dim"],
                        cfg["model"]["graph_hidden"],
                        cfg["model"]["graph_layers"],
                        cfg["model"]["n_age_buckets"],
                        cfg["model"]["n_time_buckets"],
                        cfg["model"]["gamma"],
                        cfg["model"]["dropout"],
                        cfg["model"].get("graph_agg", "mean"),
                        cfg["model"].get("graph_time_origin", "window"),
                        bool(cfg["model"].get("graph_setup_reuse", True)),
                        bool(cfg["model"].get("graph_edges_incremental", False)),
                        bool(cfg["model"].get("graph_edge_aggregation", False)),
                        bool(cfg["model"].get("graph_edge_count_aggregation", False)),
                        int(cfg["model"].get("context_rarity_budget", 0) or 0),
                    ).to(device),
                }
                if bool(cfg["train"].get("compile", False)):
                    models["seq"] = torch.compile(models["seq"])
                    models["graph"] = torch.compile(models["graph"])
                if args.eval_only:
                    # Scoring-only: reuse the checkpointed weights verbatim, so
                    # anything that changes how a fixed model is *scored* -
                    # latency, thresholds, operating points, aggregation - costs
                    # one scoring pass instead of a full retrain.
                    models["seq"].load_state_dict(resume_train_payload["seq"])
                    models["graph"].load_state_dict(
                        resume_train_payload["graph"])
                    print("[eval-only] representation training skipped; "
                          "using the checkpointed weights")
                else:
                    if resume_train_payload is not None:
                        _restore_rng(resume_train_payload)
                    # Optional per-epoch test-component probe. Diagnostic only:
                    # its output goes to epoch_probe.json and is never read by
                    # training, early stopping, calibration or thresholds.
                    probe_sink: list = []
                    probe_windows = None
                    probe_stride = int(
                        cfg["train"].get("epoch_test_probe", 0) or 0)
                    if probe_stride > 0:
                        _b, probe_windows = materialize_windows(
                            cfg, test_only=True, test_stride=probe_stride,
                            test_cap=int(
                                cfg["train"].get("epoch_test_probe_cap", 80)
                                or 0))
                        print(f"[probe] {len(probe_windows)} test windows "
                              f"sampled for the per-epoch probe")
                    train_repr(
                        cfg, vocab, models["seq"], models["graph"], parts,
                        device,
                        components=variant_components(variant, cfg),
                        unmasked=(variant == "unmasked_graph"),
                        resume=resume_train_payload, best_path=best_path,
                        probe_windows=probe_windows,
                        probe_interval=int(
                            cfg["train"].get(
                                "epoch_test_probe_interval", 1) or 1),
                        probe_sink=probe_sink,
                    )
                    if probe_sink:
                        probe_path = out_dir / "epoch_probe.json"
                        Path(probe_path).write_text(
                            json.dumps(probe_sink, indent=1), encoding="utf-8")
                        print(f"[probe] wrote {probe_path}")
                models["seq"].eval()
                models["graph"].eval()

        if two_phase_benign:
            # Representation training is complete. Release both the window
            # lists and the event objects reachable only through them before
            # materializing the calibration half.
            parts["repr_train"] = []
            parts["model_select"] = []
            benign_windows = []
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            calib_count = full_benign_limit - train_benign_count
            calib_windows, _ = materialize_windows(
                cfg, benign_only=True, benign_offset=train_benign_count,
                benign_limit_override=calib_count,
            )
            if len(calib_windows) != calib_count:
                raise SystemExit(
                    "[two-phase] expected "
                    f"{calib_count} calibration windows, found "
                    f"{len(calib_windows)}"
                )
            calib_names = (
                "comp_cal", "trend_train", "residual_ref", "score_cal"
            )
            parts.update(slice_partition_counts(
                calib_windows, split_counts, calib_names
            ))
            if semantic_ref is not None:
                merge_semantic_reference(
                    semantic_ref, build_semantic_ref(calib_windows)
                )
            benign_windows = []
            del calib_windows
            gc.collect()
            print(
                f"[two-phase] loaded {calib_count} calibration windows "
                f"(path reference now {semantic_ref.total:,} events)"
                if semantic_ref is not None else
                f"[two-phase] loaded {calib_count} calibration windows"
            )

        # 5a. score every benign partition exactly once, then slice.
        components = variant_components(variant, cfg)
        raw_partitions = collect_raw_benign_states(
            cfg, vocab, models, variant,
            {
                name: parts[name]
                for name in ("comp_cal", "trend_train", "residual_ref",
                             "score_cal")
            },
            device,
            semantic_ref=semantic_ref,
        )
        calibrators = fit_component_calibrators_from_raw(
            raw_partitions["comp_cal"], components=components)

        if getattr(args, "dump_raw_benign", None):
            rows = []
            for _name, rr in raw_partitions.items():
                rows.extend(rr)
            dump_raw_rows(
                args.dump_raw_benign, rows,
                raw_dump_components(variant, cfg), partition="benign"
            )

        # Optional: store the benign component vectors so a label-free
        # combination rule can be fitted offline (Step 1.1 of the plan).
        if getattr(args, "dump_components", None):
            dump_component_states(
                args.dump_components, raw_partitions, calibrators,
                components, include_mask, _base_weights(cfg),
                combine=_combine(cfg))

        # 5b. trend forecaster on benign states
        state_dim = len(components) * (2 if include_mask else 1)
        forecaster = None
        if forecast_mode != "none":
            forecaster_cls = FORECASTERS.get(forecast_mode) or FORECASTERS[
                "trend_gru"
            ]
            hidden = (
                0 if forecast_mode == "moving_average"
                else cfg["model"]["trend_gru_hidden"]
            )
            forecaster = forecaster_cls(state_dim, hidden).to(device)
        trend_states = build_states_from_raw(
            raw_partitions["trend_train"], calibrators,
            components=components, include_mask=include_mask,
            combine=_combine(cfg))
        have_trend = (
            train_trend(cfg, forecaster, trend_states, device,
                        forecast_mode=forecast_mode)
            if forecaster is not None else False
        )

        # 5c. residual stats from residual_ref (out-of-sample)
        residual_scorer, residual_cal = None, None
        if have_trend:
            rref_states = build_states_from_raw(
                raw_partitions["residual_ref"], calibrators,
                components=components, include_mask=include_mask,
                combine=_combine(cfg))
            residual_scorer, residual_cal = fit_residual_stats(
                cfg, forecaster, rref_states, device,
                residual_variant=residual_variant,
                forecast_mode=forecast_mode)

        # 6. threshold from benign score_cal ONLY
        sc_states = build_states_from_raw(
            raw_partitions["score_cal"], calibrators,
            components=components, include_mask=include_mask,
            base_weights=_base_weights(cfg),
            combine=_combine(cfg))
        final_cal, theta, alpha = _fit_final_calibration(
            cfg, forecaster, residual_scorer, residual_cal,
            sc_states, device, forecast_mode)
        cfg["forecast"]["alpha"] = alpha

        if save_model:
            _save_state(
                checkpoints_dir / "checkpoint.pt",
                build_checkpoint_payload(
                    cfg, vocab, models, forecaster, calibrators,
                    residual_scorer, residual_cal, final_cal, theta,
                    variant, forecast_mode, residual_variant, include_mask,
                ),
            )
            print(f"[save-model] wrote "
                  f"{checkpoints_dir / 'checkpoint.pt'}")

    if args.recalibrate:
        if not resumed:
            raise SystemExit(
                "[recalibrate] requires --resume <checkpoint.pt>"
            )
        components = variant_components(variant, cfg)
        raw_partitions = collect_raw_benign_states(
            cfg, vocab, models, variant,
            {"score_cal": parts["score_cal"]}, device,
            semantic_ref=semantic_ref)
        sc_states = build_states_from_raw(
            raw_partitions["score_cal"], calibrators,
            components=components, include_mask=include_mask,
            base_weights=_base_weights(cfg),
            combine=_combine(cfg))
        final_cal, theta, alpha = _fit_final_calibration(
            cfg, forecaster, residual_scorer, residual_cal,
            sc_states, device, forecast_mode)
        cfg["forecast"]["alpha"] = alpha
        print(f"[recalibrate] refit final calibration on "
              f"{len(parts['score_cal'])} benign score_cal windows")
        if save_model:
            _save_state(
                checkpoints_dir / "checkpoint.pt",
                build_checkpoint_payload(
                    cfg, vocab, models, forecaster, calibrators,
                    residual_scorer, residual_cal, final_cal, theta,
                    variant, forecast_mode, residual_variant, include_mask,
                ),
            )
            print("[recalibrate] saved updated checkpoint.pt")

    if args.recalibrate_trend:
        if not resumed:
            raise SystemExit(
                "[recalibrate-trend] requires --resume <checkpoint.pt>"
            )
        components = variant_components(variant, cfg)
        raw_partitions = collect_raw_benign_states(
            cfg, vocab, models, variant,
            {name: parts[name] for name in
             ("comp_cal", "trend_train", "residual_ref", "score_cal")},
            device, semantic_ref=semantic_ref)
        # 5b. retrain trend forecaster on benign states
        state_dim = len(components) * (2 if include_mask else 1)
        forecaster = None
        if forecast_mode != "none":
            forecaster_cls = FORECASTERS.get(forecast_mode) or FORECASTERS[
                "trend_gru"
            ]
            hidden = (
                0 if forecast_mode == "moving_average"
                else cfg["model"]["trend_gru_hidden"]
            )
            forecaster = forecaster_cls(state_dim, hidden).to(device)
        trend_states = build_states_from_raw(
            raw_partitions["trend_train"], calibrators,
            components=components, include_mask=include_mask,
            combine=_combine(cfg))
        have_trend = (
            train_trend(cfg, forecaster, trend_states, device,
                        forecast_mode=forecast_mode)
            if forecaster is not None else False
        )
        # 5c. residual stats from residual_ref (out-of-sample)
        residual_scorer, residual_cal = None, None
        if have_trend:
            rref_states = build_states_from_raw(
                raw_partitions["residual_ref"], calibrators,
                components=components, include_mask=include_mask,
                combine=_combine(cfg))
            residual_scorer, residual_cal = fit_residual_stats(
                cfg, forecaster, rref_states, device,
                residual_variant=residual_variant,
                forecast_mode=forecast_mode)
        # 6. final calibration + theta
        sc_states = build_states_from_raw(
            raw_partitions["score_cal"], calibrators,
            components=components, include_mask=include_mask,
            base_weights=_base_weights(cfg),
            combine=_combine(cfg))
        final_cal, theta, alpha = _fit_final_calibration(
            cfg, forecaster, residual_scorer, residual_cal,
            sc_states, device, forecast_mode)
        cfg["forecast"]["alpha"] = alpha
        print("[recalibrate-trend] refit forecaster/residual/final "
              "calibration on benign partitions")
        if save_model:
            _save_state(
                checkpoints_dir / "checkpoint.pt",
                build_checkpoint_payload(
                    cfg, vocab, models, forecaster, calibrators,
                    residual_scorer, residual_cal, final_cal, theta,
                    variant, forecast_mode, residual_variant, include_mask,
                ),
            )
            print("[recalibrate-trend] saved updated checkpoint.pt")

    if args.dump_benign_evidence:
        # Training may already have released/cleared the benign windows. Reload
        # fresh copies so the evidence dump uses exactly the frozen scoring
        # path, including the trained forecaster and residual scorer.
        if not args.warmup:
            benign_windows = []
            for _part_name in list(parts):
                parts[_part_name] = []
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        evidence_all, _ = materialize_windows(
            cfg, benign_only=True,
            benign_limit_override=full_benign_limit or None,
        )
        evidence_parts = chronological_split(
            evidence_all, cfg["data"]["splits"]
        )
        evidence_names = (
            "comp_cal", "trend_train", "residual_ref", "score_cal"
        )
        evidence_windows = [
            win for name in evidence_names
            for win in sorted(evidence_parts[name], key=lambda w: w.t_end)
        ]
        partition_by_idx = {
            win.idx: name for name in evidence_names
            for win in evidence_parts[name]
        }
        (final_scores, pred_context, _, _, raw_scores,
         _, residual_scores, base_scores, z_scores, b_scores,
         _) = online_inference(
            cfg, vocab, models, variant, forecaster, residual_scorer,
            residual_cal, final_cal, calibrators, theta, evidence_windows,
            device, use_cache=False, forecast_mode=forecast_mode,
            cache_policy="none", semantic_ref=semantic_ref,
        )
        evidence_rows = []
        for key, zvals in z_scores.items():
            ctx = pred_context[key]
            evidence_rows.append({
                "partition": partition_by_idx[int(key[0])],
                "window_idx": int(key[0]),
                "host": str(key[1]),
                "entity": str(key[2]),
                **ctx,
                "z": [float(x) for x in zvals],
                "b": [float(x) for x in b_scores[key]],
                "rcal": residual_scores.get(key),
                "base_score": float(base_scores[key]),
                "final_score": float(raw_scores[key]),
                "final_score_cal": float(final_scores[key]),
                "label": 0,
            })
        evidence_path = Path(args.dump_benign_evidence)
        evidence_path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(evidence_rows).to_parquet(
            evidence_path, index=False
        )
        print(
            f"[dump-benign-evidence] {len(evidence_rows)} rows -> "
            f"{evidence_path}"
        )
        del evidence_all, evidence_parts, evidence_windows
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if args.benign_evidence_only:
            return

    # Free the benign window graphs (and partition slices) before materializing
    # the test stream: on multi-day corpora both together exceed RAM.
    if not args.warmup:
        del benign_windows
        for _part_name in list(parts):
            parts[_part_name] = []
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    if args.stream_test:
        test_windows = stream_test_windows(cfg)
    else:
        _, test_windows = materialize_windows(cfg, test_only=True)

    # 7. online inference: one cached pass with bounded fresh verification.
    #    The cache is decision-preserving by construction (exact L0 hits +
    #    layerwise L1/L2 gating), so verifying the first N windows bounds the
    #    cost of the fresh reference instead of doubling test inference.
    verify_n = int(cfg["eval"].get("cache_verify_windows", 10) or 0)
    use_cache = (not args.no_cache) and cache_policy != "none"
    if args.stream_test:
        # A generator can only be consumed once; the cache-verification pass
        # would need a second copy of the stream, so disable it in this mode.
        use_cache = False
    if not use_cache:
        verify_n = 0
    debug_raw = os.environ.get("FLASHRT_DEBUG_CACHE") == "1"
    debug_comps = os.environ.get("FLASHRT_DEBUG_COMPONENTS") == "1"
    fresh_scores = None
    if use_cache and verify_n > 0:
        (fresh_scores, _, _, _, fresh_raw,
         fresh_comps, _, _, _, _, _) = online_inference(
            cfg, vocab, models, variant, forecaster, residual_scorer,
            residual_cal, final_cal, calibrators, theta, test_windows, device,
            use_cache=False, max_windows=verify_n,
            forecast_mode=forecast_mode, cache_policy=cache_policy,
            debug_raw=debug_raw, debug_comps=debug_comps,
            warmup_windows=benign_windows if args.warmup else None,
            semantic_ref=semantic_ref)
    else:
        fresh_raw = {}
        fresh_comps = {}
    (scores, pred_ctx, cache_stats, latencies_ms,
     raw_scores, raw_comps, residual_scores,
     base_scores, z_scores, b_scores, stream_stats) = online_inference(
        cfg, vocab, models, variant, forecaster, residual_scorer,
        residual_cal, final_cal, calibrators, theta, test_windows, device,
        use_cache=use_cache,
        forecast_mode=forecast_mode, cache_policy=cache_policy,
        debug_raw=debug_raw, debug_comps=debug_comps,
        warmup_windows=benign_windows if args.warmup else None,
        semantic_ref=semantic_ref)

    if getattr(args, "dump_raw_test", None):
        rows = [
            (k, raw, pred_ctx.get(k, {}).get("t_end", 0.0))
            for k, raw in raw_comps.items()
        ]
        dump_raw_rows(
            args.dump_raw_test, rows, raw_dump_components(variant, cfg),
            partition="test",
        )
    if debug_raw and fresh_raw:
        common_keys = set(fresh_raw) & set(raw_scores)
        diffs = sorted(
            (
                (abs(raw_scores[k] - fresh_raw[k]), k)
                for k in common_keys
            ),
            reverse=True,
        )[:10]
        print("[debug-cache] top raw final-score deltas (cached vs fresh):")
        for delta, k in diffs:
            print(
                f"  {k}: raw_cached={raw_scores[k]:.9f} "
                f"raw_fresh={fresh_raw[k]:.9f} delta={delta:.3e} "
                f"cal_delta={abs(scores[k] - fresh_scores[k]):.6f}"
            )
    if debug_comps and fresh_comps:
        comp_keys = set(fresh_comps) & set(raw_comps)
        print("[debug-cache] max per-component raw deltas (cached vs fresh):")
        all_comps = sorted({
            c for k in comp_keys for c in fresh_comps[k]
        })
        for c in all_comps:
            deltas = [
                abs(
                    (raw_comps[k].get(c) or 0.0)
                    - (fresh_comps[k].get(c) or 0.0)
                )
                for k in comp_keys
                if raw_comps[k].get(c) is not None
                and fresh_comps[k].get(c) is not None
            ]
            if deltas:
                print(
                    f"  {c}: max_delta={max(deltas):.3e} "
                    f"n_instances={len(deltas)}"
                )
    if fresh_scores is not None:
        corr = cache_correctness(scores, fresh_scores,
                                 cfg["eval"]["eps_num"], theta=theta)
        raw_corr = cache_correctness(
            raw_scores, fresh_raw, cfg["eval"]["eps_num"], theta=None
        )
        corr["delta_score_raw"] = raw_corr["delta_score"]
        corr["agreement_raw"] = raw_corr["agreement"]
        corr["decision_preserving"] = (
            corr["prediction_agreement"] == 1.0
        )
        corr["verify_windows"] = verify_n
    else:
        corr = {
            "delta_score": 0.0,
            "n_compared": 0,
            "agreement": 1.0,
            "decision_preserving": True,
            "prediction_agreement": 1.0,
            "n_prediction_flips": 0,
            "verify_windows": 0,
        }

    # 8. evaluate (labels loaded HERE only)
    label_map, stages = load_labels(cfg, pred_context=pred_ctx)
    if args.stream_test:
        n_events = int(stream_stats["n_events"])
        span_s = max(
            1e-9,
            float(stream_stats["t_max"] or 0.0)
            - float(stream_stats["t_min"] or 0.0),
        )
        host_hours = cfg["eval"]["host_hours"] or (
            max(1, len(stream_stats["hosts"])) * span_s / 3600.0
        )
    else:
        n_events = count_events(test_windows)
        host_hours = cfg["eval"]["host_hours"] or estimate_host_hours(
            test_windows)
    evaluator = LabelIndependentEvaluator(theta, cfg["eval"]["eta"])
    rank_by = _rank_by(cfg)
    eval_scores = raw_scores if rank_by == "raw" else scores
    metrics_out = evaluator.evaluate(
        eval_scores, label_map, n_events, host_hours,
        label_stages=stages, pred_context=pred_ctx)
    metrics_out["cache"] = {**corr, **cache_stats}

    # Efficiency bookkeeping (Table 6 + Section 5.6).
    infer_s = sum(latencies_ms) / 1000.0
    lat_arr = np.asarray(latencies_ms, dtype=np.float64)
    efficiency = {
        "variant": variant,
        "forecast": forecast_mode,
        "residual": residual_variant,
        "include_mask": include_mask,
        "cache_policy": cache_policy,
        "test_windows": len(lat_arr),
        "test_events": n_events,
        "inference_seconds": infer_s,
        "throughput_events_per_s": n_events / max(1e-9, infer_s),
        "window_latency_ms": {
            "mean": float(lat_arr.mean()) if lat_arr.size else 0.0,
            "p50": float(np.percentile(lat_arr, 50)) if lat_arr.size else 0.0,
            "p95": float(np.percentile(lat_arr, 95)) if lat_arr.size else 0.0,
            "p99": float(np.percentile(lat_arr, 99)) if lat_arr.size else 0.0,
            "max": float(lat_arr.max()) if lat_arr.size else 0.0,
        },
        "latency_samples_s": (lat_arr / 1000.0).tolist(),
        "scoring_only": True,
        "signature_time_s": cache_stats.get("signature_time", 0.0),
    }
    # Stream arrival rate over the covered window span.  Throughput is measured
    # on current-window events, so this is the utilization an online deployment
    # would see (service rate / arrival rate).
    if args.stream_test:
        window_span_s = max(
            1e-9,
            float(stream_stats["t_max"] or 0.0)
            - float(stream_stats["t_min"] or 0.0),
        )
    else:
        window_span_s = max(
            1e-9, len(test_windows) * float(cfg["windows"]["L_w"]))
    arrival = n_events / window_span_s
    efficiency["stream_arrival_events_per_s"] = arrival
    efficiency["utilization"] = (
        arrival / max(1e-9, efficiency["throughput_events_per_s"])
    )
    n_layers = cfg["model"]["graph_layers"]
    total_lookups = sum(
        cache_stats.get(f"L{l}_total", 0) for l in range(n_layers + 1)
    )
    efficiency["recompute_ratio"] = (
        cache_stats.get("recomputed", 0) / max(1, total_lookups)
    )
    if torch.cuda.is_available():
        efficiency["peak_gpu_mb"] = torch.cuda.max_memory_allocated() / 1e6
        efficiency["online_peak_gpu_mb"] = (
            torch.cuda.max_memory_allocated() / 1e6
        )
    try:
        import psutil
        efficiency["peak_cpu_mb"] = (
            psutil.Process(os.getpid()).memory_info().peak_wset / 1e6
        )
    except Exception:
        pass
    metrics_out["efficiency"] = efficiency
    metrics_out["experiment"] = {
        "variant": variant,
        "forecast": forecast_mode,
        "residual": residual_variant,
        "include_mask": include_mask,
        "cache_policy": cache_policy,
        "graph_agg": cfg["model"].get("graph_agg", "mean"),
        "state_combine": _combine(cfg),
        "rank_by": _rank_by(cfg),
        "graph_time_origin": cfg["model"].get("graph_time_origin", "window"),
        "graph_setup_reuse": bool(cfg["model"].get("graph_setup_reuse", True)),
        "graph_edges_incremental": bool(
            cfg["model"].get("graph_edges_incremental", False)),
        "graph_edge_aggregation": bool(
            cfg["model"].get("graph_edge_aggregation", False)),
        "graph_edge_count_aggregation": bool(
            cfg["model"].get("graph_edge_count_aggregation", False)),
        "context_rarity_budget": int(
            cfg["model"].get("context_rarity_budget", 0) or 0),
        "alpha": float(cfg["forecast"]["alpha"]),
        "alpha_selection": str(cfg["forecast"].get("alpha_selection", "fixed")),
        "impute_neutral": bool(cfg["forecast"].get("impute_neutral", False)),
        "warmup": bool(args.warmup),
        "seed": cfg["seed"],
    }
    if cross_info is not None:
        metrics_out["cross_fit"] = cross_info

    rows = []
    rank_by = _rank_by(cfg)
    for k, score in scores.items():
        # `score` is the ECDF-calibrated value; `raw_scores[k]` is A^final before
        # the ECDF. Ranking on the raw value is what avoids the saturation ties.
        rank_score = raw_scores.get(k, score) if rank_by == "raw" else score
        rows.append({
            "window_idx": k[0], "host": k[1], "entity": k[2],
            "t_end": float(pred_ctx.get(k, {}).get("t_end", 0.0)),
            "final_score": rank_score,
            "final_score_cal": score,
            "rcal": residual_scores.get(k),
            "base_score": base_scores.get(k),
            "z": z_scores.get(k),
            "b": b_scores.get(k),
            "prediction": int(rank_score > theta),
            "cached_score": rank_score,
            "label": int(label_map.get(k, 0)),
            **{
                key: pred_ctx.get(k, {}).get(key)
                for key in (
                    "q_degree_current", "q_degree_context",
                    "q_events_current", "q_events_context",
                    "q_history_windows", "q_active_nodes",
                    "q_graph_avail", "q_seq_avail",
                    "q_forecast_avail", "q_cold_start",
                    "q_context_truncated", "q_entity_type",
                )
            },
        })
    pred_df = pd.DataFrame(rows)
    from src.eval.multi_level import multi_level_metrics
    metrics_out.update(multi_level_metrics(
        pred_df, theta,
        persist_min_n=int(cfg["eval"].get("entity_min_n", 50) or 0)))
    pred_df.to_parquet(out_dir / "predictions.parquet", index=False)
    if args.profile_stages:
        report = PROF.report()
        report["test_windows"] = len(latencies_ms)
        report["wall_seconds"] = float(sum(latencies_ms) / 1000.0)
        report["experiment"] = metrics_out.get("experiment", {})
        prof_path = Path(args.profile_stages)
        prof_path.parent.mkdir(parents=True, exist_ok=True)
        prof_path.write_text(json.dumps(report, indent=1), encoding="utf-8")
        print(f"[profile] wrote {prof_path}")
        for name, st in report["stages"].items():
            print(f"[profile] {name:24s} {st['seconds']:9.2f}s "
                  f"{st['share'] * 100:5.1f}%  calls={st['calls']}")
    with open(out_dir / "metrics.json", "w", encoding="utf-8") as fh:
        json.dump(metrics_out, fh, indent=2)
    print(f"wrote {out_dir / 'metrics.json'} and predictions.parquet")
    print(json.dumps(metrics_out, indent=2))


if __name__ == "__main__":
    main()
