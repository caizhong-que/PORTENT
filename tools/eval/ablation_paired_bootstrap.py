"""Paired entity-cluster bootstrap for the revision ablation table."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from bootstrap_ci import bootstrap_diff, load_units, thresholds


DAYS = ("06", "12", "13")
SEEDS = (17, 29, 41)
COMPARISONS = (
    ("PORTENT", "Graph+Forecast"),
    ("Graph+Forecast", "NodeType"),
)


def run_path(root: Path, method: str, day: str, seed: int) -> Path:
    if method == "PORTENT":
        d = root / "outputs" / f"v4_{day}" / f"cadets_seed{seed}_flashrt_rep"
    elif method == "Graph+Forecast":
        d = root / "outputs" / f"v4_{day}" / f"cadets_seed{seed}_graph"
    elif method == "NodeType":
        d = (
            root / "outputs" / f"cadets_attack{day}_15s_full"
            / f"cadets_seed{seed}_node_type_fnone"
        )
    else:
        raise ValueError(method)
    return d / "predictions.parquet"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--out", default="outputs/_baselines/ablation_paired_bootstrap")
    args = ap.parse_args()
    root = Path(args.root)
    out = root / args.out
    out.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    for unit in ("node", "node_top2"):
        for day in DAYS:
            for seed in SEEDS:
                stream = f"4-{day}_seed{seed}"
                frames = {}
                thresholds_by_method = {}
                for method in ("PORTENT", "Graph+Forecast", "NodeType"):
                    path = run_path(root, method, day, seed)
                    frames[method] = load_units(path, unit, stream=stream)
                    t = thresholds(path.parent)
                    thresholds_by_method[method] = (
                        {stream: t} if t is not None else None
                    )
                for base_name, alt_name in COMPARISONS:
                    res = bootstrap_diff(
                        frames[base_name], frames[alt_name],
                        n_boot=args.n_boot,
                        seed=seed + (0 if unit == "node" else 10000),
                        cluster="entity",
                        theta_base=thresholds_by_method[base_name],
                        theta_alt=thresholds_by_method[alt_name],
                    )
                    rows.append({
                        "unit": unit,
                        "day": day,
                        "seed": seed,
                        "base": base_name,
                        "alt": alt_name,
                        **res,
                    })
                    print(
                        f"[{unit}] 4/{day} seed{seed} "
                        f"{base_name} vs {alt_name}: "
                        f"dAUC={res['auroc_diff']:+.4f} "
                        f"{res['auroc_diff_ci']}, "
                        f"dAP={res['auprc_diff']:+.4f} "
                        f"{res['auprc_diff_ci']}, p={res['p']:.4f}"
                    )

    detail = pd.DataFrame(rows)
    detail.to_csv(out.with_suffix(".csv"), index=False)
    (out.with_suffix(".json")).write_text(
        json.dumps(rows, indent=1), encoding="utf-8"
    )

    summary = detail.groupby(
        ["unit", "day", "base", "alt"], as_index=False
    ).agg(
        d_auc=("auroc_diff", "mean"),
        d_auc_sd=("auroc_diff", lambda x: x.std(ddof=1)),
        d_ap=("auprc_diff", "mean"),
        d_ap_sd=("auprc_diff", lambda x: x.std(ddof=1)),
        p_auc=("p_auroc", "mean"),
        p_ap=("p", "mean"),
    )
    lines = [
        "# Paired entity-cluster bootstrap",
        "",
        "| Unit | Day | Comparison | Delta AUROC | Delta AUPRC | Mean p(AUC/AP) |",
        "|---|---:|---|---:|---:|---:|",
    ]
    for _, r in summary.iterrows():
        lines.append(
            f"| {r.unit} | 4/{r.day} | {r.base} vs {r.alt} | "
            f"{r.d_auc:+.4f} ± {r.d_auc_sd:.4f} | "
            f"{r.d_ap:+.4f} ± {r.d_ap_sd:.4f} | "
            f"{r.p_auc:.4f} / {r.p_ap:.4f} |"
        )
    out.with_suffix(".md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    print(f"[ok] wrote {out.with_suffix('.md')} and CSV/JSON")


if __name__ == "__main__":
    main()
