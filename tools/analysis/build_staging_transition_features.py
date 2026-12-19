"""Build causal write->execute and producer->consumer window features."""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd


STAGING = ("/tmp", "/var/tmp", "/dev/shm")
WRITE_ACTIONS = {
    "EVENT_WRITE", "EVENT_CREATE_OBJECT", "EVENT_RENAME",
    "EVENT_TRUNCATE", "EVENT_MODIFY_FILE_ATTRIBUTES",
}
READ_ACTIONS = {"EVENT_READ", "EVENT_MMAP", "EVENT_LOADLIBRARY"}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--events",
        default=None,
    )
    parser.add_argument(
        "--raw-root",
        default="outputs/analysis/behavior_state_attribution",
    )
    parser.add_argument("--day", default="12")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument(
        "--universe-features",
        default=None,
        help="Optional parquet containing entity/window keys.",
    )
    parser.add_argument(
        "--out",
        default="outputs/analysis/staging_features/"
                "cadets_day12_transition_features.parquet",
    )
    parser.add_argument("--t0-ns", type=int, default=None)
    parser.add_argument("--last-window", type=int, default=None)
    args = parser.parse_args()

    events_path = args.events or (
        f"data/processed/cadets_e3/"
        f"cadets_attack{args.day}_15s_semantic.csv.gz"
    )
    cols = [
        "actorID", "actor_type", "objectID", "object_type",
        "action", "timestamp", "obj_path",
    ]
    events = pd.read_csv(events_path, usecols=cols)
    events = events.sort_values("timestamp", kind="stable")
    t0_ns = (
        int(events["timestamp"].min())
        if args.t0_ns is None else int(args.t0_ns)
    )
    raw_root = Path(args.raw_root)
    prefix = (
        raw_root / "raw" / f"day{args.day}_seed{args.seed}_superset"
    )
    benign_raw = pd.read_parquet(
        Path(str(prefix) + "_benign.parquet"),
        columns=["entity", "window_idx"],
    )
    test_raw = pd.read_parquet(
        Path(str(prefix) + "_test.parquet"),
        columns=["entity", "window_idx"],
    )
    last_window = (
        int(max(benign_raw.window_idx.max(), test_raw.window_idx.max()))
        if args.last_window is None else int(args.last_window)
    )
    lo = t0_ns
    hi = t0_ns + (last_window + 1) * 15_000_000_000
    events = events[events.timestamp.between(lo, hi)]

    writers: dict[str, tuple[str, int, int]] = {}
    counts: dict[tuple[str, int], dict[str, float]] = defaultdict(
        lambda: defaultdict(float)
    )
    seen_exec: set[tuple[str, int, str]] = set()
    seen_consume: set[tuple[str, int, str]] = set()
    seen_product_exec: set[tuple[str, int, str]] = set()
    seen_product_consume: set[tuple[str, int, str]] = set()

    for row in events.itertuples(index=False):
        actor = str(row.actorID or "").upper()
        obj = str(row.objectID or "").upper()
        if not actor or not obj:
            continue
        window = int((int(row.timestamp) - t0_ns) // 15_000_000_000)
        action = str(row.action or "")
        path = str(row.obj_path or "")
        is_file = str(row.object_type or "") in {
            "FILE_OBJECT_FILE", "FILE_OBJECT_DIR",
        }
        if action in WRITE_ACTIONS and is_file:
            writers[obj] = (actor, int(row.timestamp), window)
            continue
        if obj not in writers:
            continue
        writer, write_ts, write_window = writers[obj]
        staging_product = any(path.startswith(prefix) for prefix in STAGING)
        if action == "EVENT_EXECUTE":
            key = (actor, window, obj)
            if key not in seen_exec:
                seen_exec.add(key)
                counts[(actor, window)]["cur_write_exec_events"] += 1
                counts[(actor, window)]["cur_write_exec_delay_max_s"] = max(
                    counts[(actor, window)]["cur_write_exec_delay_max_s"],
                    (int(row.timestamp) - write_ts) / 1e9,
                )
                counts[(actor, window)]["cur_write_exec_from_other"] += (
                    writer != actor
                )
                if staging_product:
                    counts[(actor, window)]["cur_staging_write_exec_events"] += 1
            pkey = (writer, window, obj)
            if pkey not in seen_product_exec:
                seen_product_exec.add(pkey)
                counts[(writer, window)]["cur_products_executed"] += 1
            counts[(obj, window)]["cur_file_executed_after_write"] += 1
        elif action in READ_ACTIONS and writer != actor:
            key = (actor, window, obj)
            if key not in seen_consume:
                seen_consume.add(key)
                counts[(actor, window)]["cur_cross_producer_consumes"] += 1
            pkey = (writer, window, obj)
            if pkey not in seen_product_consume:
                seen_product_consume.add(pkey)
                counts[(writer, window)]["cur_products_consumed"] += 1
            counts[(obj, window)]["cur_file_consumed_after_write"] += 1

    rows = []
    for (entity, window), values in counts.items():
        rows.append({
            "entity": entity,
            "window_idx": window,
            **values,
        })
    cur = pd.DataFrame(rows)
    if args.universe_features:
        universe = pd.read_parquet(
            args.universe_features, columns=["entity", "window_idx"]
        )
    else:
        universe = pd.concat([benign_raw, test_raw], ignore_index=True)
    universe["entity"] = universe.entity.astype(str).str.upper()
    cur["entity"] = cur.entity.astype(str).str.upper()
    frame = universe.drop_duplicates(["entity", "window_idx"]).merge(
        cur,
        on=["entity", "window_idx"],
        how="left",
    )
    feature_cols = [
        c for c in frame.columns
        if c.startswith("cur_")
    ]
    frame[feature_cols] = frame[feature_cols].fillna(0.0)
    frame = frame.sort_values(["entity", "window_idx"])
    grouped = frame.groupby("entity", sort=False)
    for column in feature_cols:
        if "delay_max" in column:
            prior = grouped[column].cummax()
            prior = prior.groupby(frame["entity"], sort=False).shift(1)
            prior = prior.fillna(0.0)
        else:
            prior = grouped[column].cumsum() - frame[column]
        frame[column.replace("cur_", "cum_", 1)] = prior
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(out, index=False)
    print(f"[ok] wrote {out}; rows={len(frame)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
