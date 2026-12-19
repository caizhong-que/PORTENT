"""Dump per-node-window context features for the Route-B gate."""
from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.parser import stream_events
from src.data.windows import Windowizer


CONFIGS = {
    "CADETS-04-06": "configs/cadets_attack06_15s_v4.yaml",
    "CADETS-04-12": "configs/cadets_attack12_15s_v4.yaml",
    "CADETS-04-13": "configs/cadets_attack13_15s_v4.yaml",
    "THEIA-Firefox": "configs/theia_firefox_15s_v4_agg.yaml",
    "THEIA-Browser": "configs/theia_browser_15s_v4_agg.yaml",
    "CLEARSCOPE": "configs/clearscope_online_stream.yaml",
}


def window_rows(win, history_count: dict[str, int], max_context_events: int):
    cur_degree = defaultdict(set)
    ctx_degree = defaultdict(set)
    cur_events = defaultdict(int)
    ctx_events = defaultdict(int)
    entity_type = {}
    for event in win.cur_events:
        cur_degree[event.src].add(event.dst)
        cur_degree[event.dst].add(event.src)
        cur_events[event.src] += 1
        cur_events[event.dst] += 1
        entity_type.setdefault(event.src, event.src_type)
        entity_type.setdefault(event.dst, event.dst_type)
    for event in win.ctx_events:
        ctx_degree[event.src].add(event.dst)
        ctx_degree[event.dst].add(event.src)
        ctx_events[event.src] += 1
        ctx_events[event.dst] += 1
        entity_type.setdefault(event.src, event.src_type)
        entity_type.setdefault(event.dst, event.dst_type)
    rows = []
    for entity in sorted(win.eval_nodes):
        rows.append({
            "window_idx": int(win.idx),
            "t_end": float(win.t_end),
            "host": next(
                (e.host for e in win.cur_events if e.src == entity or e.dst == entity),
                "<UNK>",
            ),
            "entity": entity,
            "q_degree_current": float(len(cur_degree[entity])),
            "q_degree_context": float(len(cur_degree[entity] | ctx_degree[entity])),
            "q_events_current": float(cur_events[entity]),
            "q_events_context": float(ctx_events[entity]),
            "q_history_windows": float(history_count.get(entity, 0)),
            "q_active_nodes": float(len(win.eval_nodes)),
            "q_context_truncated": float(
                bool(max_context_events and len(win.ctx_events) >= max_context_events)
            ),
            "q_entity_type": entity_type.get(entity, "<UNK>"),
        })
    return rows


def dump_one(root: Path, name: str, config_path: str) -> None:
    with open(root / config_path, "r", encoding="utf-8") as stream:
        cfg = yaml.safe_load(stream)
    data = cfg["data"]
    windows_cfg = cfg["windows"]
    windowizer = Windowizer(
        windows_cfg["L_w"],
        windows_cfg["L_g"],
        windows_cfg["max_live_windows"],
        max_context_events=int(windows_cfg.get("max_context_events", 0) or 0),
        context_policy=windows_cfg.get("context_policy", "recent"),
        tier_recent_seconds=float(windows_cfg.get("tier_recent_seconds", 300)),
        aggregate_events=bool(windows_cfg.get("aggregate_events", False)),
        max_unique_events=int(windows_cfg.get("max_unique_events", 20000) or 0),
    )
    offset = int(data.get("test_window_offset", 0) or 0)
    limit = int(data.get("limit_test_windows", 0) or 0)
    events = stream_events(
        data["dataset"],
        str(root / data["attack_path"]),
        data.get("attack_index_path"),
        data_format=data.get("format", ""),
    )
    history_count: dict[str, int] = {}
    rows = []
    emitted = 0
    max_context_events = int(windows_cfg.get("max_context_events", 0) or 0)
    for win in windowizer.process(events):
        if win.idx < offset:
            continue
        rows.extend(window_rows(win, history_count, max_context_events))
        for entity in win.eval_nodes:
            history_count[entity] = history_count.get(entity, 0) + 1
        emitted += 1
        if limit and emitted >= limit:
            break
    out = root / "outputs/_gate_features" / f"{name}.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(out, index=False)
    print(f"[ok] {name}: {len(rows)} rows -> {out}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--only", default=None)
    args = ap.parse_args()
    root = Path(args.root)
    for name, config in CONFIGS.items():
        if args.only and name != args.only:
            continue
        dump_one(root, name, config)


if __name__ == "__main__":
    main()
