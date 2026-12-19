"""Compute Attack Detection Precision (ADP) for PORTENT node-window predictions.

ADP follows Bilot et al. (USENIX Security 2025): rank instances by anomaly
score, walk the ranking, and at each prefix compute
    precision p = TP / (TP + FP)
    D(p)       = fraction of attack stages with at least one flagged instance.
ADP is the area under the D(p) vs p curve. It is threshold-free and therefore
cannot be derived from a single operating point's TP/FP/TN/FN counts.

Usage:
    python compute_adp.py PREDICTIONS.parquet [--score final_score]
        [--label label] [--stage stage]

If the parquet has no per-instance attack-stage column, all positive instances
are treated as one attack stage (valid for single-attack runs).
"""

from __future__ import annotations

import argparse
import glob
import os
from collections import defaultdict

import numpy as np
import pyarrow.parquet as pq


def adp_from_scores(scores, labels, node2attacks):
    """Area under the detected-attacks vs precision curve (Bilot's ADP)."""
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels)
    order = np.argsort(-scores)
    total_attacks = len({a for atts in node2attacks.values() for a in atts})
    if total_attacks == 0:
        return 0.0
    tp = 0
    fp = 0
    detected = set()
    xs = [0.0]
    ys = [0.0]
    for i in order:
        if labels[i] == 1:
            tp += 1
            detected.update(node2attacks.get(i, ()))
        else:
            fp += 1
        p = tp / (tp + fp)
        xs.append(p)
        ys.append(len(detected) / total_attacks)
    # Take the max D(p) at each precision value, as in Bilot et al.
    best = defaultdict(float)
    for p, d in zip(xs, ys):
        best[p] = max(best[p], d)
    xs2 = sorted(best)
    ys2 = [best[p] for p in xs2]
    return float(np.trapz(ys2, xs2))


def best_precision_qoa(scores, labels, node2attacks):
    """Best-case attribution quality (Bilot et al.).

    Among all ranking prefixes that detect all attack stages, return the one
    with the highest precision, together with its TP/FP counts and the number
    of alerts per detected attack (=(TP+FP)/k). If no prefix detects all
    stages, use the prefix detecting the most stages with the highest
    precision.
    """
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels)
    order = np.argsort(-scores)
    total_attacks = len({a for atts in node2attacks.values() for a in atts})
    if total_attacks == 0:
        return dict(precision=0.0, tp=0, fp=0, detected=0, total=0,
                    alerts_per_attack=0.0)
    tp = 0
    fp = 0
    detected = set()
    best = None
    for i in order:
        if labels[i] == 1:
            tp += 1
            detected.update(node2attacks.get(i, ()))
        else:
            fp += 1
        p = tp / (tp + fp)
        d = len(detected)
        # maximize detected attacks first, then precision, then minimize FP
        cur = (d, p, -fp, tp, fp)
        if best is None or cur > best:
            best = cur
    d, p, _nfp, tp, fp = best
    return dict(precision=float(p), tp=int(tp), fp=int(fp), detected=int(d),
                total=int(total_attacks),
                alerts_per_attack=float((tp + fp) / total_attacks))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("parquet", nargs="+", help="predictions.parquet file(s)")
    ap.add_argument("--score", default="final_score")
    ap.add_argument("--label", default="label")
    ap.add_argument("--stage", default=None, help="optional attack-stage column")
    ap.add_argument("--entity", default="entity")
    ap.add_argument("--window", default="window_idx")
    ap.add_argument("--qoa", action="store_true",
                    help="also report best-case attribution quality (TP/FP)")
    args = ap.parse_args()

    adps = []
    for path in args.parquet:
        t = pq.read_table(path)
        cols = t.column_names
        if args.score not in cols or args.label not in cols:
            print(f"skip {path}: missing {args.score} or {args.label}")
            continue
        scores = t.column(args.score).to_numpy()
        labels = t.column(args.label).to_numpy()
        n = len(labels)
        if args.stage and args.stage in cols:
            stages = t.column(args.stage).to_numpy()
            node2attacks = {
                i: {int(stages[i])} for i in range(n) if labels[i] == 1
            }
        else:
            node2attacks = {i: {0} for i in range(n) if labels[i] == 1}
        adp = adp_from_scores(scores, labels, node2attacks)
        adps.append(adp)
        line = (f"{os.path.basename(os.path.dirname(os.path.dirname(path))):40s} "
                f"ADP = {adp:.3f}  (n={n}, positives={int(labels.sum())})")
        if args.qoa:
            q = best_precision_qoa(scores, labels, node2attacks)
            line += (f" | best-P = {q['precision']:.3f}, TP={q['tp']}, "
                     f"FP={q['fp']}, attacks {q['detected']}/{q['total']}, "
                     f"alerts/attack = {q['alerts_per_attack']:.1f}")
        print(line)
    if adps:
        print(f"\nmean ADP over {len(adps)} runs = {np.mean(adps):.3f}")


if __name__ == "__main__":
    main()
