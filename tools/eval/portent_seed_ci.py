"""Three-seed PORTENT summary with entity-stream cluster bootstrap CIs."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.eval.bootstrap_ci import NODE_KEYS, WINDOW_KEYS, bootstrap_diff


DAYS = [
    ("2018-04-06", "v4_06"),
    ("2018-04-12", "v4_12"),
    ("2018-04-13", "v4_13"),
]


def run_dir(root: Path, seed: int, folder: str) -> Path:
    return root / folder / f"cadets_seed{seed}_flashrt_rep"


def load_run(
    root: Path,
    seed: int,
    folder: str,
    day: str,
    unit: str,
    manifest: pd.DataFrame | None = None,
):
    path = run_dir(root, seed, folder) / "predictions.parquet"
    threshold = float(
        json.loads(
            (path.parent / "metrics.json").read_text(encoding="utf-8")
        )["threshold"]
    )
    frame = pd.read_parquet(
        path,
        columns=["window_idx", "host", "entity", "final_score", "label"],
    ).dropna(subset=["final_score", "label"])
    frame["stream"] = day
    if manifest is not None:
        keys = manifest.loc[
            manifest["day"].eq(day), ["window_idx", "entity"]
        ].drop_duplicates()
        frame = frame.merge(keys, on=["window_idx", "entity"], how="inner")
    if unit == "window":
        pass
    elif unit == "node_top2":
        frame = (
            frame.groupby(["stream", "entity"], as_index=False)
            .agg(
                final_score=(
                    "final_score",
                    lambda x: float(
                        np.sort(x.to_numpy(dtype=np.float64))[
                            -min(2, len(x)):
                        ].mean()
                    ),
                ),
                label=("label", "max"),
            )
        )
    else:
        raise ValueError(unit)
    # bootstrap_diff performs a paired key merge. Add a unique row key so a
    # one-sample self-bootstrap cannot turn duplicate analysis rows into a
    # Cartesian product.
    frame["_row_id"] = np.arange(len(frame), dtype=np.int64)
    return frame, threshold


def summarize(metric: dict) -> dict:
    out = {
        "auroc": metric["base_auroc"],
        "auroc_ci": metric["base_auroc_ci"],
        "auprc": metric["base_auprc"],
        "auprc_ci": metric["base_auprc_ci"],
        "n_instances": metric["n_instances"],
        "n_clusters": metric["n_clusters"],
        "n_positive": metric["n_positive"],
    }
    op = metric.get("op_base")
    if op:
        for key in ("precision", "recall", "f1", "mcc"):
            out[key] = op[key]
            out[f"{key}_ci"] = op[f"{key}_ci"]
        out["tp"] = op["tp"]
        out["fp"] = op["fp"]
        out["fn"] = op["fn"]
    return out


def mean_sd(records: list[dict]) -> dict:
    out = {}
    for key in ("auroc", "auprc", "precision", "recall", "f1", "mcc"):
        values = np.asarray([r[key] for r in records], dtype=np.float64)
        out[key] = {
            "mean": float(values.mean()),
            "sd": float(values.std(ddof=1)) if len(values) > 1 else float("nan"),
            "min": float(values.min()),
            "max": float(values.max()),
            "values": values.tolist(),
        }
    return out


def fmt_ci(ci: list[float] | tuple[float, float]) -> str:
    return f"[{ci[0]:.3f}, {ci[1]:.3f}]"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="outputs")
    ap.add_argument("--seeds", default="17,29,41")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument(
        "--manifest",
        default="outputs/_baselines/common_window_entity.parquet",
    )
    ap.add_argument("--out", default="outputs/_baselines/portent_seed_ci.md")
    ap.add_argument("--json", default="outputs/_baselines/portent_seed_ci.json")
    args = ap.parse_args()

    root = Path(args.root)
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    results: dict = {"seeds": seeds, "n_boot": args.n_boot, "units": {}}
    manifest = (
        pd.read_parquet(args.manifest)
        if args.manifest and Path(args.manifest).exists() else None
    )
    results["manifest"] = args.manifest if manifest is not None else None

    for unit in ("window", "node_top2"):
        per_seed: dict[str, dict[str, dict]] = {}
        for seed in seeds:
            frames = []
            thresholds = {}
            seed_days = {}
            for day, folder in DAYS:
                frame, theta = load_run(
                    root, seed, folder, day, unit, manifest=manifest
                )
                frames.append(frame)
                thresholds[day] = theta
                metric = bootstrap_diff(
                    frame,
                    frame,
                    n_boot=args.n_boot,
                    seed=seed,
                    cluster="entity_stream",
                    keys=(WINDOW_KEYS if unit == "window" else NODE_KEYS)
                    + ["_row_id"],
                    theta_base=theta,
                    theta_alt=theta,
                )
                seed_days[day] = summarize(metric)
            pooled = pd.concat(frames, ignore_index=True)
            pooled["_row_id"] = np.arange(len(pooled), dtype=np.int64)
            pooled_metric = bootstrap_diff(
                pooled,
                pooled,
                n_boot=args.n_boot,
                seed=seed,
                cluster="entity_stream",
                keys=(WINDOW_KEYS if unit == "window" else NODE_KEYS)
                + ["_row_id"],
                theta_base=thresholds,
                theta_alt=thresholds,
            )
            seed_days["pooled"] = summarize(pooled_metric)
            per_seed[str(seed)] = seed_days
        results["units"][unit] = {
            "per_seed": per_seed,
            "cross_seed": {
                day: mean_sd([per_seed[str(s)][day] for s in seeds])
                for day in [d for d, _ in DAYS] + ["pooled"]
            },
        }

    Path(args.json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.json).write_text(
        json.dumps(results, indent=1, allow_nan=True), encoding="utf-8"
    )

    lines = [
        "# PORTENT three-seed cluster-bootstrap summary",
        "",
        "Bootstrap unit: entity x test stream (whole entity trace within a day).",
        f"Seeds: {', '.join(map(str, seeds))}; replicates: {args.n_boot}.",
        "",
    ]
    for unit, title in (("window", "Node-window"), ("node_top2", "Entity top-2")):
        lines.extend([
            f"## {title}",
            "",
            "| Seed | Day | AUROC [95% CI] | AUPRC [95% CI] | P [95% CI] | R [95% CI] | F1 [95% CI] |",
            "|---:|---|---|---|---|---|---|",
        ])
        for seed in seeds:
            for day in [d for d, _ in DAYS] + ["pooled"]:
                r = results["units"][unit]["per_seed"][str(seed)][day]
                lines.append(
                    f"| {seed} | {day} | {r['auroc']:.4f} {fmt_ci(r['auroc_ci'])} | "
                    f"{r['auprc']:.4f} {fmt_ci(r['auprc_ci'])} | "
                    f"{r['precision']:.3f} {fmt_ci(r['precision_ci'])} | "
                    f"{r['recall']:.3f} {fmt_ci(r['recall_ci'])} | "
                    f"{r['f1']:.3f} {fmt_ci(r['f1_ci'])} |"
                )
        lines.extend([
            "",
            "### Across-seed descriptive variation",
            "",
            "| Day | AUROC mean +/- SD | AUPRC mean +/- SD | F1 mean +/- SD |",
            "|---|---:|---:|---:|",
        ])
        for day in [d for d, _ in DAYS] + ["pooled"]:
            r = results["units"][unit]["cross_seed"][day]
            lines.append(
                f"| {day} | {r['auroc']['mean']:.4f} +/- {r['auroc']['sd']:.4f} | "
                f"{r['auprc']['mean']:.4f} +/- {r['auprc']['sd']:.4f} | "
                f"{r['f1']['mean']:.4f} +/- {r['f1']['sd']:.4f} |"
            )
        lines.append("")
    lines.extend([
        "The per-seed intervals quantify test-entity sampling uncertainty. "
        "The across-seed mean and SD describe training-seed variation; with "
        "only three seeds this is not a stable seed-population confidence interval.",
        "",
    ])
    Path(args.out).write_text("\n".join(lines), encoding="utf-8")
    print(f"[ok] wrote {args.out} and {args.json}")


if __name__ == "__main__":
    main()
