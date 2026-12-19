"""Multi-stage ADP for PORTENT using real GT stage membership.

Single-stage ADP collapses each run to one attack; the published baseline
ADP (Bilot et al.) is multi-stage (D(p) = fraction of GT attack stages
detected at node-level precision p). This script reconstructs stage
membership from window timestamps and computes both per-run and pooled
multi-stage ADP, then compares against our single-stage values.
"""
import gzip
import json

import numpy as np
import pandas as pd


RUNS = {
    "CADETS 4/6": ("outputs/cadets_attack06_15s_full/cadets_seed17_flashrt_rep",
                   "data/processed/cadets_e3/cadets_attack06_15s.csv.gz",
                   "data/processed/cadets_e3/attack_stages.json",
                   "data/processed/cadets_e3/cadets_labels_06.json"),
    "CADETS 4/12": ("outputs/cadets_attack12_15s_full/cadets_seed17_flashrt_rep",
                    "data/processed/cadets_e3/cadets_attack12_15s.csv.gz",
                    "data/processed/cadets_e3/attack_stages.json",
                    "data/processed/cadets_e3/cadets_labels_12.json"),
    "CADETS 4/13": ("outputs/cadets_attack13_15s_full/cadets_seed17_flashrt_rep",
                    "data/processed/cadets_e3/cadets_attack13_15s.csv.gz",
                    "data/processed/cadets_e3/attack_stages.json",
                    "data/processed/cadets_e3/cadets_labels_13.json"),
    "THEIA Firefox": ("outputs/theia_firefox_15s/theia_seed17_flashrt_rep",
                      "data/processed/theia_e3/theia_firefox_test.csv.gz",
                      "data/processed/cadets_e3/theia_attack_stages.json",
                      "data/processed/theia_e3/theia_firefox_labels.json"),
    "THEIA Browser": ("outputs/theia_browser_15s/theia_seed17_flashrt_rep",
                      "data/processed/theia_e3/theia_browser_test.csv.gz",
                      "data/processed/cadets_e3/theia_attack_stages.json",
                      "data/processed/theia_e3/theia_browser_labels.json"),
    "CLEARSCOPE": ("outputs/clearscope_e3/clearscope_seed17_flashrt_rep",
                   "data/processed/clearscope_e3/clearscope_test_attack.csv.gz",
                   "data/processed/clearscope_e3/clearscope_attack_stages.json",
                   "data/processed/clearscope_e3/clearscope_labels.json"),
}


def first_ts(csv_path: str) -> float:
    with gzip.open(csv_path, "rt", encoding="utf-8", errors="replace",
                   newline="") as fh:
        for line in fh:
            if line.startswith("actorID"):
                continue
            return int(line.split(",")[5]) / 1e9
    return 0.0


def multi_stage_adp(scores, y, stage_of, total_stages):
    """D(p) = fraction of stages detected at precision p (Bilot multi-stage)."""
    order = np.argsort(-scores, kind="stable")
    tp = fp = 0
    detected = set()
    best = {}
    for i in order:
        if y[i] == 1:
            tp += 1
            detected.update(stage_of.get(i, ()))
        else:
            fp += 1
        p = tp / (tp + fp)
        best[p] = max(best.get(p, 0.0), len(detected) / total_stages)
    # D(p) = max D among prefixes with precision >= p; integrate step curve
    ps = sorted(best, reverse=True)
    area = 0.0
    prev = ps[0]
    cur = 0.0
    for p in ps:
        cur = max(cur, best[p])
        area += cur * (prev - p)
        prev = p
    return area


def main() -> None:
    single = {}
    multi = {}
    for name, (d, csv_path, stages_path, labels_path) in RUNS.items():
        df = pd.read_parquet(f"{d}/predictions.parquet")
        t_first = first_ts(csv_path)
        labels = set(json.load(open(labels_path)))
        stages = json.load(open(stages_path))
        # in-span stages (overlap the run's window time range)
        w0, w1 = int(df["window_idx"].min()), int(df["window_idx"].max())
        t_lo = t_first + w0 * 15.0
        t_hi = t_first + (w1 + 1) * 15.0
        in_span = [s for s in stages
                   if int(s["end_ns"]) / 1e9 >= t_lo and
                   int(s["start_ns"]) / 1e9 <= t_hi]
        # per-instance stage membership (entity, window time)
        win_time = t_first + df["window_idx"].to_numpy() * 15.0
        stage_of = {}
        for i, (ent, wt, lab) in enumerate(zip(df["entity"],
                                               win_time, df["label"])):
            if lab < 1:
                continue
            mem = tuple(s["id"] for s in in_span
                        if int(s["start_ns"]) / 1e9 <= wt <= int(s["end_ns"]) / 1e9)
            if mem:
                stage_of[i] = mem
        # entity-max aggregation
        g = df.groupby("entity").agg(score=("final_score", "max"),
                                     label=("label", "max"))
        y = (g["label"] >= 1).astype(int).to_numpy()
        s = g["score"].to_numpy(dtype=float)
        # map entity index -> stage set
        ent_idx = {e: k for k, e in enumerate(g.index)}
        e_stage = {}
        for i, (ent, wt) in enumerate(zip(df["entity"], win_time)):
            if ent in ent_idx:
                e_stage.setdefault(ent_idx[ent], set()).update(
                    s2["id"] for s2 in in_span
                    if int(s2["start_ns"]) / 1e9 <= wt <= int(s2["end_ns"]) / 1e9
                )
        e_stage = {k: tuple(v) for k, v in e_stage.items()}
        total = len(in_span)
        single[name] = multi_stage_adp(s, y, {i: ("a",) for i in range(len(y))
                                              if y[i] == 1}, 1)
        multi[name] = multi_stage_adp(s, y, e_stage, total)
        print(f"{name}: stages={total} single-stage ADP={single[name]:.4f} "
              f"multi-stage ADP={multi[name]:.4f}")

    # pooled multi-stage over the 3 days (entity instances pooled, all stages)
    all_s, all_y, all_stage = [], [], []
    stage_offset = {}
    for name, (d, csv_path, stages_path, labels_path) in RUNS.items():
        df = pd.read_parquet(f"{d}/predictions.parquet")
        t_first = first_ts(csv_path)
        stages = json.load(open(stages_path))
        w0, w1 = int(df["window_idx"].min()), int(df["window_idx"].max())
        t_lo = t_first + w0 * 15.0
        t_hi = t_first + (w1 + 1) * 15.0
        in_span = [s for s in stages
                   if int(s["end_ns"]) / 1e9 >= t_lo and
                   int(s["start_ns"]) / 1e9 <= t_hi]
        for s2 in in_span:
            stage_offset.setdefault(s2["id"], len(stage_offset))
        g = df.groupby("entity").agg(score=("final_score", "max"),
                                     label=("label", "max"))
        win_time = t_first + df["window_idx"].to_numpy() * 15.0
        ent_idx = {e: k + len(all_s) for k, e in enumerate(g.index)}
        e_stage = {}
        for ent, wt in zip(df["entity"], win_time):
            if ent in ent_idx:
                e_stage.setdefault(ent_idx[ent], set()).update(
                    stage_offset[s2["id"]] for s2 in in_span
                    if int(s2["start_ns"]) / 1e9 <= wt <= int(s2["end_ns"]) / 1e9
                )
        all_s.append(g["score"].to_numpy(dtype=float))
        all_y.append((g["label"] >= 1).astype(int).to_numpy())
        all_stage.append(e_stage)
    S = np.concatenate(all_s)
    Y = np.concatenate(all_y)
    stg = {}
    for e in all_stage:
        stg.update(e)
    pooled = multi_stage_adp(S, Y, stg, len(stage_offset))
    print(f"POOLED CADETS: total stages={len(stage_offset)} "
          f"multi-stage ADP={pooled:.4f}")


if __name__ == "__main__":
    main()
