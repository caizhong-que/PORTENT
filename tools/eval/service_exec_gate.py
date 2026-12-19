"""Service-parent EXECUTE gate (attack-type-specific operating point).

Attack signature: network-service processes (sshd/master/inetd/...) executing
novel low-frequency binaries (e.g. /tmp/XIM, /tmp/tmux-1002). Benign
service-executed children are high-frequency (per-connection spawns), so a
low service-execute count is the novelty discriminator.

Pipeline (CPU-only, no model/GPU needed for the gate itself):
  1. scan the test-span events for EVENT_EXECUTE rows;
  2. parent name = the row's `path` field (src process name), child = objectID;
  3. keep children whose parent is in the service set;
  4. per child: service-execute count + parent set;
  5. optional low-frequency filter (--max-exec) to drop benign spawn loops;
  6. rank candidates by node-level max final_score (from predictions) and
     report TP@K / P@K against the official GT labels.

Usage:
  python tools/eval/service_exec_gate.py --config configs/cadets_attack12_15s.yaml \
      --predictions outputs/cadets_attack12_15s_full/cadets_seed17_flashrt_rep/predictions.parquet \
      --out outputs/cadets_attack12_15s_full/service_exec_gate_12.json
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
import run as R


DEFAULT_SERVICES = ("sshd", "master", "inetd", "nginx", "apache",
                    "httpd", "xinetd", "cron", "atd", "lighttpd", "postfix")


def _first_ts(path):
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        next(fh)
        row = next(fh).strip().split(",")
    return int(row[5])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--predictions", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--services", default=",".join(DEFAULT_SERVICES),
                    help="comma-separated parent program names to match")
    ap.add_argument("--max-exec", type=int, default=0,
                    help="if >0, keep only children with <= this many "
                         "service-executes (low-frequency novelty filter)")
    ap.add_argument("--top-k", nargs="+", type=int, default=[5, 10, 20])
    args = ap.parse_args()

    cfg = R.load_config(args.config)
    stream = Path(cfg["data"]["attack_path"])
    offset = int(cfg["data"].get("test_window_offset", 0))
    limit = int(cfg["data"].get("limit_test_windows", 0))
    first = _first_ts(stream)
    t0 = first + offset * 15 * 10**9
    t1 = first + (offset + (limit or 10**9)) * 15 * 10**9
    services = {s.strip().lower() for s in args.services.split(",") if s.strip()}

    counts = defaultdict(int)
    parents = defaultdict(set)
    with gzip.open(stream, "rt", encoding="utf-8") as fh:
        rd = csv.DictReader(fh)
        for row in rd:
            if row["action"] != "EVENT_EXECUTE":
                continue
            ts = int(row["timestamp"])
            if ts < t0 or ts >= t1:
                continue
            parent = row["path"].strip().lower()
            if parent in services:
                child = row["objectID"]
                counts[child] += 1
                parents[child].add(parent)

    pred = pd.read_parquet(args.predictions)
    g = pred.groupby("entity").agg(final=("final_score", "max"),
                                   label=("label", "max"))
    cand = pd.DataFrame(
        [(u, counts[u], ",".join(sorted(parents[u])))
         for u in counts],
        columns=["entity", "n_exec", "parents"]).set_index("entity")
    cand = cand.join(g, how="left")
    if args.max_exec > 0:
        cand = cand[cand["n_exec"] <= args.max_exec]
    cand = cand.sort_values("final", ascending=False)

    report = {
        "services": sorted(services),
        "max_exec": args.max_exec,
        "n_candidates": int(len(cand)),
        "n_gt_in_candidates": int(cand["label"].fillna(0).sum()),
        "operating_points": {},
        "candidates": [
            {"entity": u, "n_exec": int(r["n_exec"]), "parents": r["parents"],
             "final": None if pd.isna(r["final"]) else round(float(r["final"]), 4),
             "label": int(r["label"] or 0)}
            for u, r in cand.iterrows()
        ],
    }
    for k in args.top_k:
        t = cand.head(k)
        tp = int(t["label"].fillna(0).sum())
        report["operating_points"][f"top{k}"] = {
            "tp": tp, "alerts": k,
            "precision": round(tp / k, 4),
            "recall": round(tp / max(1, int(cand["label"].fillna(0).sum())), 4),
        }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[gate] candidates={report['n_candidates']} "
          f"GT={report['n_gt_in_candidates']}")
    for k, v in report["operating_points"].items():
        print(f"  {k}: TP={v['tp']} P={v['precision']:.2f} R={v['recall']:.2f}")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
