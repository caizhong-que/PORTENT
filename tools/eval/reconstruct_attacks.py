"""Attack reconstruction / causality analysis (attribution-quality module).

Path D of the attribution plan, following ORTHRUS (USENIX Security 2025)
Section 4.5 adapted to FLASH-RT's node-window scoring:

  1. candidate entities = top-K by residual-sum with a persistence gate;
  2. for each candidate p, build the directed provenance graph from its
     flagged (attack-period) windows' current + context events;
  3. backward trace (ancestors) and forward trace (descendants) of p up to
     a hop limit; entry = no in-edges, exit = no out-edges (context-limited);
  4. dependency graph D_e = nodes on some path between entry/exit e and p;
  5. criticality f_C(e) = mean over D_e of (normalized degree + normalized
     anomaly score), anomaly = entity max residual in flagged windows;
  6. output the attack summary graph for the best entry/exit pair, plus
     QoA metrics (graph size, malicious-node precision/recall).

Usage:
  python tools/eval/reconstruct_attacks.py --config configs/cadets.yaml
      --predictions outputs/cadets/cadets_seed17_flashrt_rep/predictions.parquet
      --out outputs/cadets/reconstruction.json
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict, deque
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import pandas as pd

import run as R


def build_graph(windows, max_events: int):
    """Directed typed provenance graph from window events.

    Node key is (host, entity); edges are (src, rel, dst, ts, host) with
    source/destination roles tracked separately for tracing.
    """
    out_edges: dict = defaultdict(set)   # node -> {(dst, rel, ts)}
    in_edges: dict = defaultdict(set)    # node -> {(src, rel, ts)}
    events = []
    for win in sorted(windows, key=lambda w: w.t_end):
        events.extend(win.cur_events)
        events.extend(win.ctx_events)
        if len(events) >= max_events:
            events = events[-max_events:]
            break
    for e in events:
        src = (e.host, e.src)
        dst = (e.host, e.dst)
        out_edges[src].add((dst, e.rel, e.timestamp))
        in_edges[dst].add((src, e.rel, e.timestamp))
    return out_edges, in_edges, len(events)


def trace(out_edges, in_edges, start, hop_limit: int, forward: bool):
    """BFS over forward (src->dst) or backward (dst->src) edges."""
    seen = {start}
    queue = deque([(start, 0)])
    while queue:
        node, hop = queue.popleft()
        if hop >= hop_limit:
            continue
        nbrs = (out_edges[node] if forward else in_edges[node])
        for nbr, _, _ in nbrs:
            if nbr not in seen:
                seen.add(nbr)
                queue.append((nbr, hop + 1))
    seen.discard(start)
    return seen


def reachable_within(out_edges, subgraph, start):
    """Nodes reachable from start following out-edges restricted to subgraph."""
    seen = set()
    stack = [start]
    while stack:
        node = stack.pop()
        for nbr, _, _ in out_edges[node]:
            if nbr in subgraph and nbr not in seen:
                seen.add(nbr)
                stack.append(nbr)
    return seen


def reverse_reachable_within(in_edges, subgraph, start):
    """Nodes that can reach start following in-edges restricted to subgraph."""
    seen = set()
    stack = [start]
    while stack:
        node = stack.pop()
        for nbr, _, _ in in_edges[node]:
            if nbr in subgraph and nbr not in seen:
                seen.add(nbr)
                stack.append(nbr)
    return seen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/cadets.yaml")
    ap.add_argument("--predictions", required=True)
    ap.add_argument("--out", default="outputs/cadets/reconstruction.json")
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--min-n", type=int, default=50)
    ap.add_argument("--hop-limit", type=int, default=3)
    ap.add_argument("--max-windows", type=int, default=30,
                    help="max flagged windows per candidate used for the graph")
    ap.add_argument("--max-graph-events", type=int, default=300000)
    ap.add_argument("--attack-start", type=int, default=350)
    ap.add_argument("--attack-end", type=int, default=514)
    args = ap.parse_args()

    cfg = R.load_config(args.config)
    benign_windows, test_windows = R.materialize_windows(cfg)
    test_windows = sorted(test_windows, key=lambda w: w.t_end)
    by_idx = {w.idx: w for w in test_windows}
    print(f"test windows={len(test_windows)}")

    pred = pd.read_parquet(args.predictions)
    pred["_r"] = pred["rcal"].fillna(0.0)
    ent = pred.groupby("entity").agg(
        n=("final_score", "size"), score=("_r", "sum"),
        label=("label", "max"))
    cand = ent[(ent["n"] >= args.min_n)].sort_values("score",
                                                     ascending=False)
    candidates = cand.head(args.top_k)
    malicious = set(ent[ent["label"] == 1].index)
    print(f"candidates={len(candidates)} (top-{args.top_k}, n>="
          f"{args.min_n}); malicious entities={len(malicious)}")

    # per-entity max rcal in the attack window range (anomaly reference)
    ar = pred[(pred["window_idx"] >= args.attack_start)
              & (pred["window_idx"] <= args.attack_end)]
    ent_anomaly = ar.groupby("entity")["rcal"].max().fillna(0.0)
    # windows where each entity appears in the attack range
    ent_wins = (ar.groupby("entity")["window_idx"]
                .apply(lambda s: sorted(set(s))).to_dict())

    report = {"candidates": {}, "summary": {}}
    all_mal_in_graph = 0
    all_graph_nodes = 0
    covered = set()

    for p in candidates.index:
        wins = [by_idx[i] for i in ent_wins.get(p, [])
                if i in by_idx][-args.max_windows:]
        if not wins:
            continue
        out_edges, in_edges, n_events = build_graph(
            wins, args.max_graph_events)
        host_p = (ar.loc[ar["entity"] == p, "host"]
                 .mode(dropna=True))
        if len(host_p) == 0:
            continue
        pk = (str(host_p.iloc[0]), p)
        if pk not in (set(out_edges) | set(in_edges)):
            continue
        anc = trace(out_edges, in_edges, pk, args.hop_limit, forward=False)
        des = trace(out_edges, in_edges, pk, args.hop_limit, forward=True)
        entries = [n for n in anc if not in_edges[n]]
        exits = [n for n in des if not out_edges[n]]
        traced = anc | des | {pk}
        deg_all = {n: len(out_edges[n]) + len(in_edges[n]) for n in traced}
        dmin, dmax = min(deg_all.values()), max(deg_all.values())
        dspan = (dmax - dmin) or 1.0
        anom_all = {n: float(ent_anomaly.get(n[1], 0.0)) for n in traced}
        amin, amax = min(anom_all.values()), max(anom_all.values())
        aspan = (amax - amin) or 1.0

        def dependency_set(root_set, forward: bool):
            best = None
            best_score = -1.0
            for e in root_set:
                if forward:
                    # nodes on some p -> e path within the descendant set
                    from_p = reachable_within(out_edges, des, pk)
                    D = {n for n in from_p
                         if e in reachable_within(out_edges, des, n)}
                else:
                    # nodes on some e -> p path within the ancestor set
                    from_e = reachable_within(out_edges, anc, e)
                    to_p = reverse_reachable_within(in_edges, anc, pk)
                    D = from_e & to_p
                D = D | {pk}
                if len(D) < 2:
                    continue
                scores = [
                    (deg_all[n] - dmin) / dspan
                    + (anom_all[n] - amin) / aspan
                    for n in D
                ]
                f_c = sum(scores) / len(scores)
                if f_c > best_score:
                    best_score = f_c
                    best = (e, D, f_c)
            return best

        best_entry = dependency_set(entries, forward=False)
        best_exit = dependency_set(exits, forward=True)
        graph = (best_entry[1] if best_entry else set()) | (
            best_exit[1] if best_exit else set()) | {pk}
        if len(graph) < 2:
            graph = traced   # fallback: report the full traced subgraph

        mal_in_graph = sorted({k[1] for k in graph if k[1] in malicious})
        covered |= set(mal_in_graph)
        all_mal_in_graph += len(mal_in_graph)
        all_graph_nodes += len(graph)
        n_edges = sum(
            1 for n in graph
            for dst, _, _ in out_edges[n]
            if dst in graph
        )
        report["candidates"][p] = {
            "score": float(cand.loc[p, "score"]),
            "n_windows": int(cand.loc[p, "n"]),
            "graph_windows": len(wins),
            "graph_events": int(n_events),
            "graph_nodes": len(graph),
            "graph_edges": int(n_edges),
            "ancestors": len(anc),
            "descendants": len(des),
            "entries": len(entries),
            "exits": len(exits),
            "entry_criticality": (round(best_entry[2], 3)
                                  if best_entry else None),
            "exit_criticality": (round(best_exit[2], 3)
                                 if best_exit else None),
            "malicious_in_graph": mal_in_graph,
            "reconstruction_precision": (
                len(mal_in_graph) / len(graph) if graph else 0.0),
            "reconstruction_recall": (
                len(mal_in_graph) / len(malicious) if malicious else 0.0),
        }
        print(f"[rec] {p}: graph={len(graph)} nodes/{n_edges} edges, "
              f"malicious={len(mal_in_graph)}, entry_c={best_entry[2]:.3f}"
              if best_entry else
              f"[rec] {p}: graph={len(graph)} nodes/{n_edges} edges, "
              f"malicious={len(mal_in_graph)}")

    report["summary"] = {
        "n_candidates": len(report["candidates"]),
        "n_malicious_entities": len(malicious),
        "malicious_entities_covered_by_graphs": sorted(covered),
        "fraction_malicious_covered": (
            len(covered) / len(malicious) if malicious else 0.0),
        "avg_graph_nodes": (all_graph_nodes /
                            max(1, len(report["candidates"]))),
        "avg_malicious_per_graph": (
            all_mal_in_graph / max(1, len(report["candidates"]))),
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, ensure_ascii=False)
    print(json.dumps(report["summary"], indent=2, ensure_ascii=False))
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
