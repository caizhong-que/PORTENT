"""Reconstruction-enhanced detection (closed loop), ORTHRUS-style.

Pipeline:
  1. per attack window: kmeans high-confidence cluster over the top-K
     scored nodes -> POI seeds;
  2. backward dependency trace (hop limit) from each POI in that window's
     graph -> subgraph; count how many POI traces cover each entity
     (chain_hits = cross-window chain consensus);
  3. consensus gate: keep entities with chain_hits >= chain_min (pushes
     single-window diffusion FPs out);
  4. rank the gated entities by their node score and report top-K
     (pulls chain TPs in);
  5. confusion matrix TP/FP/TN/FN + P/R/F1/MCC vs the official GT labels.

Usage:
  python tools/eval/reconstruct_enhanced_eval.py --config configs/cadets_...yaml
      --predictions runs_.../predictions.parquet
      --attack-start 2556 --attack-end 2624
      --out runs_.../reconstruct_enhanced.json
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict, deque
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

import run as R


def build_graph(win, max_events: int = 300000):
    out_edges = defaultdict(set)
    in_edges = defaultdict(set)
    events = list(win.cur_events) + list(win.ctx_events)
    if len(events) > max_events:
        events = events[-max_events:]
    for e in events:
        src = (e.host, e.src)
        dst = (e.host, e.dst)
        out_edges[src].add((dst, e.rel, e.timestamp))
        in_edges[dst].add((src, e.rel, e.timestamp))
    return out_edges, in_edges


def trace_back(in_edges, start, hop: int = 3):
    seen = set()
    dist = {}
    queue = deque([(start, 0)])
    while queue:
        node, h = queue.popleft()
        if h >= hop:
            continue
        for nbr, _, _ in in_edges[node]:
            if nbr not in seen:
                seen.add(nbr)
                dist[nbr] = h + 1
                queue.append((nbr, h + 1))
    return seen, dist


def kmeans_pois(scores, entities, top_k: int = 20):
    if len(entities) < 2:
        return set()
    order = np.argsort(scores)[-top_k:]
    top = scores[order].reshape(-1, 1)
    if np.unique(top).size < 2:
        return set()
    km = KMeans(n_clusters=2, random_state=0, n_init=10)
    labels = km.fit_predict(top)
    hi = int(np.argmax(km.cluster_centers_.flatten()))
    return {entities[i] for i in order[labels == hi]}


def mcc(tp, fp, tn, fn):
    den = ((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)) ** 0.5
    return float((tp * tn - fp * fn) / den) if den else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--predictions", required=True)
    ap.add_argument("--attack-start", type=int, required=True)
    ap.add_argument("--attack-end", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--top-k", type=int, default=20,
                    help="kmeans candidate pool per window")
    ap.add_argument("--hop", type=int, default=3,
                    help="backward dependency hop limit")
    ap.add_argument("--chain-min", type=int, default=2,
                    help="consensus gate: min POI traces covering an entity")
    ap.add_argument("--rank-k", nargs="+", type=int, default=[20, 50, 100, 200],
                    help="top-K operating points to report")
    ap.add_argument("--score", choices=["max", "sum"], default="max")
    ap.add_argument("--dump", default=None,
                    help="optional parquet with per-entity diagnostics "
                         "(chain_hits, min_hop, scores, label)")
    args = ap.parse_args()

    cfg = R.load_config(args.config)
    _, test_windows = R.materialize_windows(cfg, test_only=True)
    by_idx = {w.idx: w for w in test_windows}
    pred = pd.read_parquet(args.predictions)
    entity_label = pred.groupby("entity")["label"].max()

    chain_hits = defaultdict(int)
    min_hop = {}
    n_pois = n_windows = 0
    for wid in range(args.attack_start, args.attack_end + 1):
        win = by_idx.get(wid)
        if win is None:
            continue
        ws = pred[pred["window_idx"] == wid]
        if ws.empty:
            continue
        pois = kmeans_pois(ws["final_score"].to_numpy(),
                           ws["entity"].tolist(), top_k=args.top_k)
        if not pois:
            continue
        n_windows += 1
        n_pois += len(pois)
        oe, ie = build_graph(win)
        for poi in pois:
            h = ws[ws["entity"] == poi]["host"].mode()
            if len(h) == 0:
                continue
            pk = (str(h.iloc[0]), poi)
            if pk not in ie and pk not in oe:
                continue
            sub, dist = trace_back(ie, pk, hop=args.hop)
            for n in (sub | {pk}):
                e = n[1]
                chain_hits[e] += 1
                d = dist.get(n, 0)
                min_hop[e] = min(min_hop.get(e, 99), d)

    g = pred.groupby("entity").agg(
        score_max=("final_score", "max"),
        score_sum=("final_score", "sum"),
    )
    df = pd.DataFrame({
        "score_max": g["score_max"],
        "score_sum": g["score_sum"],
        "chain_hits": pd.Series(chain_hits),
        "min_hop": pd.Series(min_hop),
    }).fillna(0)
    y = entity_label.reindex(df.index).fillna(0).astype(int).to_numpy()
    gt_total = int(y.sum())

    score_col = "score_max" if args.score == "max" else "score_sum"
    gated = df[df["chain_hits"] >= args.chain_min]
    gated_idx = gated.index
    y_gated = entity_label.reindex(gated_idx).fillna(0).astype(int).to_numpy()
    s_gated = gated[score_col].to_numpy()

    report = {
        "attack_range": [args.attack_start, args.attack_end],
        "windows_with_poi": n_windows,
        "pois_total": n_pois,
        "subgraph_entities": int((df["chain_hits"] > 0).sum()),
        "gated_entities": int(len(gated_idx)),
        "gt_total": gt_total,
        "gt_in_subgraph": int(((df["chain_hits"] > 0)
                               & entity_label.reindex(df.index)
                               .fillna(0).astype(bool)).sum()),
        "params": {"top_k": args.top_k, "hop": args.hop,
                   "chain_min": args.chain_min, "score": args.score},
        "operating_points": {},
    }
    for K in args.rank_k:
        if len(gated_idx) == 0:
            continue
        order = np.argsort(s_gated)[::-1][:min(K, len(gated_idx))]
        tp = int(y_gated[order].sum())
        fp = K - tp
        fn = gt_total - tp
        tn = len(y) - tp - fp - fn
        report["operating_points"][f"top{K}"] = {
            "tp": tp, "fp": fp, "tn": tn, "fn": fn,
            "precision": round(tp / max(1, tp + fp), 4),
            "recall": round(tp / max(1, tp + fn), 4),
            "f1": round(2 * tp / max(1, 2 * tp + fp + fn), 4),
            "mcc": round(mcc(tp, fp, tn, fn), 4),
        }

    if args.dump:
        dump = df.assign(
            entity_label=entity_label.reindex(df.index).fillna(0).astype(int),
        ).reset_index().rename(columns={"index": "entity"})
        dump.to_parquet(args.dump, index=False)
        print(f"[dump] wrote {args.dump} ({len(dump)} entities)")

    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    print(f"wrote {args.out}")
    print(f"subgraph={report['subgraph_entities']} gated={report['gated_entities']} "
          f"GT={gt_total} (in subgraph {report['gt_in_subgraph']})")
    for k, v in report["operating_points"].items():
        print(f"  {k}: TP={v['tp']} FP={v['fp']} P={v['precision']} "
              f"R={v['recall']} F1={v['f1']} MCC={v['mcc']}")


if __name__ == "__main__":
    main()
