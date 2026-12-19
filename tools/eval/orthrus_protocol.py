"""ORTHRUS protocol-aligned node-level evaluation for FLASH-RT.

Mirrors ORTHRUS's node-level evaluation protocol (USENIX Sec'25) so that the
two detectors can be compared on the same metric shape:

  * ground truth   = ORTHRUS per-attack node CSVs (node_Nginx_Backdoor_*.csv)
  * test span      = configurable window range of the same member stream
                     (default: the full post-calibration remainder of the day)
  * node score     = max (or mean) of the node's per-window final scores over
                     the test span   [ORTHRUS: max/mean of edge losses]
  * threshold      = two operating points:
                       - theta: FLASH-RT's benign-only calibrated threshold
                       - max_val: ORTHRUS-style max over the calibration
                         (benign) windows, applied to our score scale
  * ano variant    = ORTHRUS's kmeans top-K anomaly-cluster mode
  * metrics        = TP/FP/TN/FN, Precision, Recall, F1, MCC, ROC-AUC, AUPRC

Labels are used only at the final evaluation step, after all scores exist.

Usage:
  python tools/eval/orthrus_protocol.py \
      --config configs/cadets.yaml \
      --checkpoint outputs/cadets/cadets_seed17_flashrt_rep/checkpoints/checkpoint.pt \
      --test-offset 0 \
      --out outputs/cadets/orthrus_protocol_alignment.json

Ground truth defaults to the canonical processed labels file
(data/processed/cadets_e3/cadets_labels.json, generated once from the ORTHRUS
node_Nginx_Backdoor_*.csv files). Pass --gt to override with raw GT CSVs.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import numpy as np
import pandas as pd
import torch
from sklearn.cluster import KMeans
from sklearn.metrics import (
    auc,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

import run as R


DEFAULT_GT_LABELS = "data/processed/cadets_e3/cadets_labels.json"


def load_gt_nodes(gt_paths):
    """Official GT node UUIDs from ORTHRUS CSVs (uuid, label, node_id) or,
    JSON label files (list of UUIDs), or by default from the canonical
    processed labels file."""
    nodes = set()
    if gt_paths:
        for gt_path in gt_paths:
            if str(gt_path).endswith(".json"):
                with open(gt_path, "r", encoding="utf-8") as fh:
                    for value in json.load(fh):
                        if str(value).strip():
                            nodes.add(str(value).strip().upper())
            else:
                with open(gt_path, "r", encoding="utf-8") as fh:
                    for row in csv.reader(fh):
                        if row:
                            nodes.add(str(row[0]).strip().upper())
        return nodes, list(gt_paths)
    with open(DEFAULT_GT_LABELS, "r", encoding="utf-8") as fh:
        for value in json.load(fh):
            if str(value).strip():
                nodes.add(str(value).strip().upper())
    return nodes, [DEFAULT_GT_LABELS]


def compute_mcc(tp: int, fp: int, tn: int, fn: int) -> float:
    num = tp * tn - fp * fn
    den = ((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)) ** 0.5
    return float(num / den) if den > 0 else 0.0


def threshold_metrics(scores: np.ndarray, y: np.ndarray, thr: float):
    pred = (scores > thr).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = (2 * precision * recall / (precision + recall)
          if precision + recall else 0.0)
    return {
        "threshold": float(thr),
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "mcc": round(compute_mcc(tp, fp, tn, fn), 4),
        "n_alerts": int(pred.sum()),
    }


def kmeans_ano_metrics(scores: np.ndarray, y: np.ndarray, node_ids: list,
                       top_k: int = 20):
    """ORTHRUS 'ano' variant: KMeans over the top-K scored nodes; the higher
    cluster is flagged."""
    order = np.argsort(scores)
    top_idx = order[-top_k:]
    top_scores = scores[top_idx].reshape(-1, 1)
    if len(top_scores) < 2:
        return {"tp": 0, "fp": 0, "tn": 0, "fn": 0, "n_alerts": 0}
    km = KMeans(n_clusters=2, random_state=0, n_init=10)
    labels = km.fit_predict(top_scores)
    high = int(np.argmax(km.cluster_centers_.flatten()))
    flagged = set(top_idx[labels == high].tolist())
    pred = np.zeros_like(scores, dtype=int)
    for i in flagged:
        pred[i] = 1
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {
        "top_k": top_k,
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "n_alerts": int(pred.sum()),
        "flagged_top": sorted(
            node_ids[i] for i in sorted(flagged)
        ),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/cadets.yaml")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--gt", nargs="*", default=None,
                    help="optional ORTHRUS GT CSVs; default: canonical "
                         "data/processed/cadets_e3/cadets_labels.json")
    ap.add_argument("--test-offset", type=int, default=300)
    ap.add_argument("--test-limit", type=int, default=0,
                    help="0 = rest of the stream")
    ap.add_argument("--limit-benign", type=int, default=0,
                    help="cap benign (calibration) scoring windows "
                         "(default: test-offset)")
    ap.add_argument("--skip-benign", action="store_true",
                    help="skip the benign scoring pass; ORTHRUS-style max "
                         "threshold is degenerate on bounded calibrated "
                         "scores, so theta + kmeans-ano are the operating "
                         "points")
    ap.add_argument("--out", default="outputs/cadets/"
                                     "orthrus_protocol_alignment.json")
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--debug-comps", action="store_true",
                    help="collect per-node-window raw components and "
                         "per-event maxima and report component-level "
                         "node aggregation")
    args = ap.parse_args()

    cfg = R.load_config(args.config)
    R.set_seed(cfg["seed"])
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    device = R.get_device(cfg["train"]["device"])

    # Ground truth: official ORTHRUS node set (upper-cased UUIDs)
    gt_nodes, gt_sources = load_gt_nodes(args.gt)
    print(f"[orthrus-protocol] GT nodes: {len(gt_nodes)} from {gt_sources}")

    payload = R._load_state(args.checkpoint)
    (vocab, models, forecaster, calibrators, residual_scorer,
     residual_cal, final_cal, theta) = R.restore_checkpoint(cfg, payload,
                                                             device)
    variant = payload["variant"]
    forecast_mode = payload["forecast"]

    # Windows: benign (calibration) = pre-attack part; test = requested span
    cfg["data"]["limit_benign_windows"] = (
        args.limit_benign or args.test_offset)
    cfg["data"]["test_window_offset"] = args.test_offset
    cfg["data"]["limit_test_windows"] = args.test_limit
    if args.skip_benign:
        benign_windows, test_windows = [], R.materialize_windows(
            cfg, test_only=True)[1]
    else:
        benign_windows, test_windows = R.materialize_windows(cfg)
    print(f"[orthrus-protocol] benign windows={len(benign_windows)} "
          f"test windows={len(test_windows)} "
          f"(idx {test_windows[0].idx}..{test_windows[-1].idx})")

    # Score the benign (calibration) windows statefully -> ORTHRUS-style
    # max_val threshold on our score scale (degenerate: ECDF calibration caps
    # benign maxima at 1.0). Optional and skipped by default.
    max_val_thr = None
    if not args.skip_benign:
        (ben_scores, ben_ctx, _, _, _, _, _) = R.online_inference(
            cfg, vocab, models, variant, forecaster, residual_scorer,
            residual_cal, final_cal, calibrators, theta, benign_windows,
            device, use_cache=False, forecast_mode=forecast_mode,
            cache_policy="none")
        ben_vals = np.array(list(ben_scores.values()), dtype=np.float64)
        max_val_thr = float(ben_vals.max()) if ben_vals.size else 1.0
        print(f"[orthrus-protocol] theta={theta:.6f} "
              f"max_benign={max_val_thr:.6f} "
              f"(ORTHRUS-style threshold) n_benign_scores={ben_vals.size}")
    else:
        print(f"[orthrus-protocol] theta={theta:.6f} "
              f"(benign scoring skipped; max_benign threshold omitted)")

    # Score the test span
    (scores, pred_ctx, cache_stats, latencies_ms, raw_scores, raw_comps,
    residual_scores) = R.online_inference(
        cfg, vocab, models, variant, forecaster, residual_scorer,
        residual_cal, final_cal, calibrators, theta, test_windows, device,
        use_cache=False, forecast_mode=forecast_mode, cache_policy="none",
        debug_comps=args.debug_comps)
    infer_s = sum(latencies_ms) / 1000.0
    print(f"[orthrus-protocol] test inference {infer_s:.1f}s "
          f"for {len(test_windows)} windows")

    # Node-level aggregation (ORTHRUS: max / mean per node over test span)
    node_max: dict[str, float] = {}
    node_mean: dict[str, float] = {}
    node_raw_max: dict[str, float] = {}
    node_raw_mean: dict[str, float] = {}
    node_n: dict[str, int] = {}
    node_windows: dict[str, list[int]] = {}
    node_scores: dict[str, list[float]] = {}
    node_raw_scores: dict[str, list[float]] = {}
    for key, score in scores.items():
        _, _, entity = key
        node_max[entity] = max(node_max.get(entity, 0.0), float(score))
        node_mean[entity] = node_mean.get(entity, 0.0) + float(score)
        node_n[entity] = node_n.get(entity, 0) + 1
        node_windows.setdefault(entity, []).append(int(key[0]))
        node_scores.setdefault(entity, []).append(float(score))
        raw = float(raw_scores.get(key, score))
        node_raw_max[entity] = max(node_raw_max.get(entity, 0.0), raw)
        node_raw_mean[entity] = node_raw_mean.get(entity, 0.0) + raw
        node_raw_scores.setdefault(entity, []).append(raw)
    for entity in node_mean:
        node_mean[entity] /= node_n[entity]
        node_raw_mean[entity] /= node_n[entity]

    # Within-window percentile ranks of calibrated scores (scale-free,
    # breaks the ECDF saturation ties that hurt max-aggregation).
    win_scores: dict[int, list[float]] = {}
    win_entities: dict[int, list[str]] = {}
    for key, score in scores.items():
        wid, _, entity = key
        win_scores.setdefault(wid, []).append(float(score))
        win_entities.setdefault(wid, []).append(entity)
    win_rank: dict[int, dict[str, float]] = {}
    for wid, vals in win_scores.items():
        arr = np.asarray(vals, dtype=np.float64)
        order = np.argsort(np.argsort(arr))
        pct = (order + 1) / arr.size
        win_rank[wid] = {
            e: float(p) for e, p in zip(win_entities[wid], pct)
        }
    node_max_pct: dict[str, float] = {}
    node_n_top1pct: dict[str, int] = {}
    for key, score in scores.items():
        wid, _, entity = key
        p = win_rank[wid][entity]
        node_max_pct[entity] = max(node_max_pct.get(entity, 0.0), p)
        if p >= 0.99:
            node_n_top1pct[entity] = node_n_top1pct.get(entity, 0) + 1

    node_ids = sorted(node_max.keys())
    y = np.array([int(n in gt_nodes) for n in node_ids], dtype=int)
    max_scores = np.array([node_max[n] for n in node_ids], dtype=np.float64)
    mean_scores = np.array([node_mean[n] for n in node_ids], dtype=np.float64)
    raw_max_scores = np.array(
        [node_raw_max[n] for n in node_ids], dtype=np.float64)
    raw_mean_scores = np.array(
        [node_raw_mean[n] for n in node_ids], dtype=np.float64)
    max_pct_scores = np.array(
        [node_max_pct.get(n, 0.0) for n in node_ids], dtype=np.float64)
    n_top1_scores = np.array(
        [node_n_top1pct.get(n, 0) for n in node_ids], dtype=np.float64)
    mean_top3 = np.array([
        float(np.mean(sorted(node_scores[n])[-3:])) if node_scores[n] else 0.0
        for n in node_ids
    ], dtype=np.float64)
    print(f"[orthrus-protocol] nodes evaluated={len(node_ids)} "
          f"GT present={int(y.sum())}")

    def rank_metrics(scores_arr):
        try:
            auroc = float(roc_auc_score(y, scores_arr))
        except ValueError:
            auroc = float("nan")
        precision, recall, _ = precision_recall_curve(y, scores_arr)
        auprc = float(auc(recall, precision))
        p_at_k = {}
        for k in (10, 20, 48, 100, 200):
            order = np.argsort(scores_arr)[::-1][:k]
            hits = int(y[order].sum())
            p_at_k[f"p@{k}"] = round(hits / k, 4)
            p_at_k[f"hits@{k}"] = hits
        return {"auroc": round(auroc, 4), "auprc": round(auprc, 4),
                **p_at_k}

    node_max_agg = {
        **rank_metrics(max_scores),
        "threshold_theta": threshold_metrics(max_scores, y, theta),
        "kmeans_ano": kmeans_ano_metrics(
            max_scores, y, node_ids, top_k=args.top_k),
    }
    node_mean_agg = {
        **rank_metrics(mean_scores),
        "threshold_theta": threshold_metrics(mean_scores, y, theta),
    }
    if max_val_thr is not None:
        node_max_agg["threshold_max_benign"] = threshold_metrics(
            max_scores, y, max_val_thr)
        node_mean_agg["threshold_max_benign"] = threshold_metrics(
            mean_scores, y, max_val_thr)

    desat_variants = {
        "raw_max": raw_max_scores,
        "raw_mean": raw_mean_scores,
        "max_within_window_percentile": max_pct_scores,
        "n_top1pct_windows": n_top1_scores,
        "mean_top3_windows": mean_top3,
    }
    node_desat = {
        name: {**rank_metrics(arr)} for name, arr in desat_variants.items()
    }

    node_components = {}
    if args.debug_comps and raw_comps:
        comp_names = sorted({
            c for comp in raw_comps.values() for c in comp
        })
        comp_node_vals = {
            c: defaultdict(list) for c in comp_names
        }
        for key, comp in raw_comps.items():
            _, _, entity = key
            for c in comp_names:
                if comp.get(c) is not None:
                    comp_node_vals[c][entity].append(float(comp[c]))
        for c in comp_names:
            node_components[f"comp_{c}_max"] = np.array([
                max(comp_node_vals[c].get(n, [0.0])) for n in node_ids
            ], dtype=np.float64)
            node_components[f"comp_{c}_mean"] = np.array([
                float(np.mean(comp_node_vals[c].get(n, [0.0])))
                for n in node_ids
            ], dtype=np.float64)

        # Persist per-node-window calibrated scores and components so later
        # aggregation variants can be tested offline without re-running
        # inference.
        comp_rows = []
        for key, comp in raw_comps.items():
            wid, host, entity = key
            row = {
                "window_idx": wid, "host": host, "entity": entity,
                "final_score": float(scores.get(key, float("nan"))),
                "raw_score": float(raw_scores.get(key, float("nan"))),
            }
            for c in comp_names:
                row[c] = comp.get(c)
            comp_rows.append(row)
        comp_df = pd.DataFrame(comp_rows)
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        parquet_path = os.path.splitext(args.out)[0] + "_node_windows.parquet"
        comp_df.to_parquet(parquet_path, index=False)
        print(f"[orthrus-protocol] saved per-node-window scores to "
              f"{parquet_path} ({len(comp_df)} rows)")

    out = {
        "protocol": "ORTHRUS node-level alignment (FLASH-RT scores)",
        "gt_files": list(args.gt),
        "n_gt_nodes": len(gt_nodes),
        "test_windows": [test_windows[0].idx, test_windows[-1].idx],
        "test_window_count": len(test_windows),
        "n_nodes_evaluated": len(node_ids),
        "n_gt_present": int(y.sum()),
        "theta": float(theta),
        "max_benign_threshold": max_val_thr,
        "node_max_agg": node_max_agg,
        "node_mean_agg": node_mean_agg,
        "node_desat_variants": node_desat,
        "node_component_variants": {
            name: {**rank_metrics(arr)}
            for name, arr in node_components.items()
        },
        "gt_node_presence": {
            n: {
                "max_score": node_max.get(n),
                "n_windows": node_n.get(n, 0),
                "windows": node_windows.get(n, []),
            }
            for n in sorted(gt_nodes)
        },
    }

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    print(f"wrote {args.out}")
    print(json.dumps({
        "n_gt_present": out["n_gt_present"],
        "node_max_agg": out["node_max_agg"],
        "node_mean_agg": out["node_mean_agg"],
    }, indent=2))


if __name__ == "__main__":
    main()
