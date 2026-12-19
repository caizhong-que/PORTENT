"""Compare two bootstrap reports (cluster resampling vs i.i.d. resampling).

Reads two ``ci_report.json`` files produced by ``tools/eval/ci_report.py``
and prints the matched comparisons side by side, so the effect of moving from
i.i.d. node--window resampling to cluster resampling can be read off
directly (interval width and significance decisions).

Usage:
    python tools/eval/ci_compare.py \
        --a outputs/_ci_report/ci_report.json \
        --b outputs/_ci_report/ci_report_iid.json \
        --label-a entity --label-b iid \
        --out outputs/_ci_report/iid_vs_cluster.md
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def load(path: str) -> dict:
    rows = json.loads(Path(path).read_text(encoding="utf-8"))
    return {(r["family"], r["unit"], r["comparison"]): r for r in rows}


def width(ci) -> float:
    return float(ci[1] - ci[0])


def sig(row: dict) -> bool:
    lo, hi = row["auprc_diff_ci"]
    return not (lo <= 0.0 <= hi)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--label-a", default="A")
    ap.add_argument("--label-b", default="B")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    a, b = load(args.a), load(args.b)
    shared = sorted(k for k in a if k in b)

    lines = [
        f"# {args.label_a} vs {args.label_b} resampling",
        "",
        f"Matched comparisons: {len(shared)}. Intervals are 95% percentile "
        "intervals of the paired difference; a comparison is significant when "
        "the interval excludes zero.",
        "",
        f"| Family | Unit | Comparison | {args.label_a}: ΔAUPRC [95% CI] | "
        f"{args.label_b}: ΔAUPRC [95% CI] | width ratio "
        f"({args.label_a}/{args.label_b}) | significance |",
        "|---|---|---|---|---|---|---|",
    ]
    flips = 0
    for k in shared:
        ra, rb = a[k], b[k]
        sa, sb = sig(ra), sig(rb)
        if sa != sb:
            flips += 1
        ratio = width(ra["auprc_diff_ci"]) / max(1e-12, width(rb["auprc_diff_ci"]))
        if sa == sb:
            verdict = "same"
        else:
            verdict = "FLIP"
        mark_a = "sig" if sa else "ns"
        mark_b = "sig" if sb else "ns"
        lines.append(
            f"| {k[0]} | {k[1]} | {k[2]} | {ra['auprc_diff']:+.4f} "
            f"[{ra['auprc_diff_ci'][0]:+.4f}, {ra['auprc_diff_ci'][1]:+.4f}] | "
            f"{rb['auprc_diff']:+.4f} "
            f"[{rb['auprc_diff_ci'][0]:+.4f}, {rb['auprc_diff_ci'][1]:+.4f}] | "
            f"{ratio:.2f}x | {verdict}: {args.label_a}={mark_a}, "
            f"{args.label_b}={mark_b} |"
        )
    lines += ["", f"Significance flips: **{flips}** of {len(shared)}.", ""]
    table = "\n".join(lines)
    print(table)
    if args.out:
        Path(args.out).write_text(table, encoding="utf-8")
        print(f"[ok] wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
