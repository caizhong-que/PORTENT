"""Paired entity-cluster bootstrap for the benign-only context gate."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from bootstrap_ci import bootstrap_diff


def load_method(frame: pd.DataFrame, day: str, mode: str,
                method: str) -> pd.DataFrame:
    part = frame[
        frame.day.eq(day)
        & frame.conformal_mode.eq(mode)
        & frame.method.eq(method)
    ][["window_idx", "entity", "label", "final_score"]].copy()
    part["stream"] = day
    return part


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--scores",
        default="outputs/_baselines/context_gate_benign_seed17_scores.parquet",
    )
    ap.add_argument(
        "--out",
        default="outputs/_baselines/context_gate_bootstrap.md",
    )
    ap.add_argument("--n-boot", type=int, default=1000)
    args = ap.parse_args()
    frame = pd.read_parquet(args.scores)
    rows = []
    for mode in ("global", "context"):
        for day in sorted(frame.day.unique()):
            for unit in ("node", "node_top2"):
                score_frame = frame[
                    frame.day.eq(day)
                    & frame.conformal_mode.eq(mode)
                ].copy()
                def units(method):
                    d = load_method(score_frame, day, mode, method)
                    if unit == "node":
                        return d.groupby(
                            ["stream", "entity"], as_index=False
                        ).agg(final_score=("final_score", "max"),
                              label=("label", "max"))
                    return d.groupby(
                        ["stream", "entity"], as_index=False
                    ).apply(
                        lambda g: pd.Series({
                            "final_score": float(
                                g.final_score.nlargest(
                                    min(2, len(g))
                                ).mean()
                            ),
                            "label": int(g.label.max()),
                        }),
                        include_groups=False,
                    ).reset_index()
                graph = units("graph_only")
                fixed = units("fixed_equal")
                avail = units("availability_gate")
                for base_name, base, alt_name, alt in (
                    ("availability_gate", avail, "graph_only", graph),
                    ("availability_gate", avail, "fixed_equal", fixed),
                ):
                    res = bootstrap_diff(
                        base, alt, n_boot=args.n_boot,
                        seed=17, cluster="entity",
                        keys=["stream", "entity"],
                    )
                    rows.append({
                        "mode": mode, "day": day, "unit": unit,
                        "base": base_name, "alt": alt_name, **res,
                    })
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    Path(out.with_suffix(".json")).write_text(
        json.dumps(rows, indent=1), encoding="utf-8"
    )
    lines = [
        "# Benign-only context gate: paired bootstrap",
        "",
        "| Mode | Day | Unit | Comparison | dAUC [95% CI] | dAP [95% CI] | p |",
        "|---|---:|---|---|---|---|---:|",
    ]
    for r in rows:
        lines.append(
            f"| {r['mode']} | {r['day']} | {r['unit']} | "
            f"{r['base']} vs {r['alt']} | "
            f"{r['auroc_diff']:+.4f} [{r['auroc_diff_ci'][0]:+.4f}, "
            f"{r['auroc_diff_ci'][1]:+.4f}] | "
            f"{r['auprc_diff']:+.4f} [{r['auprc_diff_ci'][0]:+.4f}, "
            f"{r['auprc_diff_ci'][1]:+.4f}] | {r['p']:.4f} |"
        )
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"[ok] wrote {out}")


if __name__ == "__main__":
    main()
