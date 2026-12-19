"""Cluster-bootstrap confidence intervals for the paper's result tables.

Runs the paired cluster bootstrap in ``tools/eval/bootstrap_ci.py`` over the
stored runs and writes the confidence intervals that accompany

  * the main comparison (PORTENT vs the NodeType control) per dataset,
  * the objective ablation (CADETS, three days pooled, seed 17),
  * the forecast / residual / state ablation (CADETS, pooled, seed 17),
  * the per-seed spread of PORTENT (descriptive).

Resampling is over entities by default (``--cluster entity``), so every
node--window instance of a sampled node travels together and both methods
are evaluated on the same resampled units. ``--cluster stream`` resamples
whole test streams instead.

Both analysis units are reported:

  node    s_v = max_t A_{t,v} within a stream (the paper's node-level table)
  window  raw node--window instances (the granularity the earlier i.i.d.
          bootstrap wrongly treated as independent)

Usage:
    python tools/eval/ci_report.py --n-boot 1000 \
        --out outputs/_ci_report/ci_report.md \
        --json outputs/_ci_report/ci_report.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bootstrap_ci import (  # noqa: E402
    NODE_KEYS, WINDOW_KEYS, bootstrap_diff, holm_correct, load_units, thresholds,
)


CADETS_DAYS = ["06", "12", "13"]
THEIA_STREAMS = ["firefox", "browser"]

# dataset -> (streams, reference run dir, control run dir)
MAIN = {
    "E3-CADETS": (
        CADETS_DAYS,
        "outputs/cadets_attack{day}_15s_full/cadets_seed{seed}_flashrt_rep",
        "outputs/cadets_attack{day}_15s_full/cadets_seed{seed}_node_type_fnone",
    ),
    "E3-THEIA": (
        THEIA_STREAMS,
        "outputs/theia_{day}_15s/theia_seed{seed}_flashrt_rep",
        "outputs/theia_{day}_node_type/theia_seed{seed}_node_type_fnone",
    ),
    "E3-CLEARSCOPE": (
        ["e3"],
        "outputs/clearscope_e3/clearscope_seed{seed}_flashrt_rep",
        "outputs/clearscope_e3/clearscope_seed{seed}_node_type_fnone",
    ),
}

OBJECTIVE_VARIANTS = {
    "NodeType": "node_type_fnone",
    "Seq": "seq_fnone",
    "Graph": "graph_fnone",
    "Seq+Graph": "seq_graph_fnone",
    "Unmasked-Graph": "unmasked_graph_fnone",
}

FORECAST_VARIANTS = {
    "No-Forecasting": "flashrt_rep_fnone",
    "LSTM": "flashrt_rep_flstm",
    "Current-State": "flashrt_rep_fcurrent_state",
    "No-Mask-State": "flashrt_rep_nomask",
    "Euclidean-Residual": "flashrt_rep_reuclidean",
    "Uncentered-Mahalanobis": "flashrt_rep_runcentered_mahalanobis",
}

CADETS_RUN = "outputs/cadets_attack{day}_15s_full/cadets_seed17_{variant}"
CADETS_REF = "outputs/cadets_attack{day}_15s_full/cadets_seed17_flashrt_rep"


def _pool(paths, unit: str, stream_of) -> pd.DataFrame:
    frames = []
    for p in paths:
        p = Path(p) / "predictions.parquet"
        frames.append(load_units(p, unit, stream=stream_of(p)))
    return pd.concat(frames, ignore_index=True)


def _pooled_run(paths, unit: str, streams, run_dir_for_theta):
    frames = []
    thetas: dict[str, float] = {}
    for day, path in zip(streams, paths):
        p = Path(path) / "predictions.parquet"
        frames.append(load_units(p, unit, stream=day))
        t = thresholds(path)
        if t is not None:
            thetas[day] = t
    return pd.concat(frames, ignore_index=True), (thetas or None)


def compare(name: str, family: str, base_paths: list[str], alt_paths: list[str],
            streams: list[str], unit: str, args) -> dict:
    base, theta_base = _pooled_run(base_paths, unit, streams, None)
    alt, theta_alt = _pooled_run(alt_paths, unit, streams, None)
    keys = NODE_KEYS if unit == "node" else WINDOW_KEYS
    res = bootstrap_diff(
        base, alt, n_boot=args.n_boot, seed=args.seed,
        cluster=args.cluster, keys=keys,
        theta_base=theta_base, theta_alt=theta_alt,
    )
    res["comparison"] = name
    res["family"] = family
    res["unit"] = unit
    res["streams"] = list(streams)
    res["theta_base"] = theta_base
    res["theta_alt"] = theta_alt
    print(f"[ci] {family:11s} {unit:6s} {name:34s} n={res['n_instances']:7d} "
          f"clusters={res['n_clusters']:7d} "
          f"dAUPRC={res['auprc_diff']:+.4f} "
          f"CI=[{res['auprc_diff_ci'][0]:+.4f},{res['auprc_diff_ci'][1]:+.4f}] "
          f"p={res['p']:.4f}")
    return res


def main_table(unit: str, args) -> list[dict]:
    out = []
    for ds, (streams, ref_tmpl, alt_tmpl) in MAIN.items():
        refs = [ref_tmpl.format(day=d, seed=17) for d in streams]
        alts = [alt_tmpl.format(day=d, seed=17) for d in streams]
        missing = [p for p in refs + alts if not (Path(p) / "predictions.parquet").exists()]
        if missing:
            print(f"[skip] {ds}: missing {missing}")
            continue
        out.append(compare(f"{ds}: PORTENT vs NodeType", "main", refs, alts,
                           streams, unit, args))
    return out


def ablation_table(unit: str, variants: dict, family: str, args) -> list[dict]:
    out = []
    refs = [CADETS_REF.format(day=d) for d in CADETS_DAYS]
    for label, variant in variants.items():
        alts = [CADETS_RUN.format(day=d, variant=variant) for d in CADETS_DAYS]
        if any(not (Path(p) / "predictions.parquet").exists() for p in alts):
            print(f"[skip] {family}: {label} missing runs")
            continue
        out.append(compare(f"CADETS: PORTENT vs {label}", family, refs, alts,
                           CADETS_DAYS, unit, args))
    return out


def seed_spread(unit: str, args) -> list[dict]:
    """Descriptive per-seed intervals for PORTENT alone (diff vs itself)."""
    out = []
    for ds, (streams, ref_tmpl, _) in MAIN.items():
        for seed in (17, 29, 41):
            refs = [ref_tmpl.format(day=d, seed=seed) for d in streams]
            if any(not (Path(p) / "predictions.parquet").exists() for p in refs):
                continue
            frame, theta = _pooled_run(refs, unit, streams, None)
            res = bootstrap_diff(frame, frame, n_boot=args.n_boot,
                                 seed=args.seed, cluster=args.cluster,
                                 keys=NODE_KEYS if unit == "node" else WINDOW_KEYS,
                                 theta_base=theta, theta_alt=theta)
            res["comparison"] = f"{ds}: PORTENT seed {seed}"
            res["family"] = "seed_spread"
            res["unit"] = unit
            res["seed"] = seed
            res["descriptive"] = True
            print(f"[ci] seed_spread {unit:6s} {res['comparison']:34s} "
                  f"AUPRC={res['base_auprc']:.4f} "
                  f"[{res['base_auprc_ci'][0]:.4f},{res['base_auprc_ci'][1]:.4f}] "
                  f"AUROC={res['base_auroc']:.4f} "
                  f"[{res['base_auroc_ci'][0]:.4f},{res['base_auroc_ci'][1]:.4f}]")
            out.append(res)
    return out


def fmt_ci(ci, digits=4):
    return f"[{ci[0]:.{digits}f}, {ci[1]:.{digits}f}]"


def fmt_p(p, n_boot: int) -> str:
    """Bootstrap p-values are bounded below by 1/(n_boot+1)."""
    if p is None:
        return "--"
    if not p * n_boot >= 1.0:      # p == 0 or below resolution
        return "<0.001" if n_boot >= 1000 else f"<{1.0 / n_boot:.3f}"
    return f"{p:.4f}"


def render(rows: list[dict], args) -> str:
    if args.cluster == "entity":
        cluster_note = ("all node--window instances of a sampled node stay "
                        "together, and both methods are evaluated on the same "
                        "resampled units")
    else:
        cluster_note = args.cluster
    lines = [
        "# Paired cluster-bootstrap confidence intervals",
        "",
        f"Resampling: **{args.cluster}** clusters "
        f"({cluster_note}). "
        f"Bootstrap replicates: {args.n_boot}. Point estimates are computed on "
        "the full sample; intervals are percentile intervals.",
        "",
    ]
    families = {
        "main": "Main comparison: PORTENT vs NodeType control",
        "ablation_objectives": "Objective ablation (CADETS, 3 days pooled, seed 17)",
        "ablation_forecast": "Forecast / residual / state ablation (CADETS, pooled, seed 17)",
        "seed_spread": "Descriptive per-seed intervals for PORTENT",
    }
    for family, title in families.items():
        sub = [r for r in rows if r["family"] == family]
        if not sub:
            continue
        for unit in ("node", "window"):
            urows = [r for r in sub if r["unit"] == unit]
            if not urows:
                continue
            lines += [f"## {title} — unit = {unit}", ""]
            if family == "seed_spread":
                lines += [
                    "| Run | n | clusters | AUPRC [95% CI] | AUROC [95% CI] | "
                    "Precision [95% CI] | Recall [95% CI] |",
                    "|---|---|---|---|---|---|---|",
                ]
                for r in urows:
                    prec = r.get("op_base", {})
                    rec = r.get("op_base", {})
                    lines.append(
                        f"| {r['comparison']} | {r['n_instances']} | "
                        f"{r['n_clusters']} | {r['base_auprc']:.4f} "
                        f"{fmt_ci(r['base_auprc_ci'])} | {r['base_auroc']:.4f} "
                        f"{fmt_ci(r['base_auroc_ci'])} | "
                        f"{prec.get('precision', float('nan')):.3f} "
                        f"{fmt_ci(prec.get('precision_ci', (float('nan'),) * 2))} | "
                        f"{rec.get('recall', float('nan')):.3f} "
                        f"{fmt_ci(rec.get('recall_ci', (float('nan'),) * 2))} |"
                    )
            else:
                lines += [
                    "| Comparison | n | clusters | AUPRC ref [95% CI] | "
                    "AUPRC alt [95% CI] | ΔAUPRC [95% CI] | ΔAUROC [95% CI] | "
                    "p | p (Holm) |",
                    "|---|---|---|---|---|---|---|---|---|",
                ]
                for r in urows:
                    lines.append(
                        f"| {r['comparison']} | {r['n_instances']} | "
                        f"{r['n_clusters']} | {r['base_auprc']:.4f} "
                        f"{fmt_ci(r['base_auprc_ci'])} | {r['alt_auprc']:.4f} "
                        f"{fmt_ci(r['alt_auprc_ci'])} | {r['auprc_diff']:+.4f} "
                        f"{fmt_ci(r['auprc_diff_ci'])} | {r['auroc_diff']:+.4f} "
                        f"{fmt_ci(r['auroc_diff_ci'])} | "
                        f"{fmt_p(r['p'], r['n_boot'])} | "
                        f"{fmt_p(r.get('p_holm'), r['n_boot'])} |"
                    )
                # operating-point block
                lines += ["", "Operating points at each method's own "
                              "benign-calibrated threshold:", "",
                          "| Comparison | Precision ref → alt | Recall ref → alt | "
                          "F1 ref → alt | ΔMCC [95% CI] |", "|---|---|---|---|---|"]
                for r in urows:
                    ob, oa = r.get("op_base"), r.get("op_alt")
                    if not ob or not oa:
                        continue
                    dm = r["op_diff"]["mcc"]
                    lines.append(
                        f"| {r['comparison']} | {ob['precision']:.3f} → "
                        f"{oa['precision']:.3f} | {ob['recall']:.3f} → "
                        f"{oa['recall']:.3f} | {ob['f1']:.3f} → {oa['f1']:.3f} | "
                        f"{dm['diff']:+.3f} {fmt_ci(dm['ci'], 3)} |"
                    )
            lines.append("")
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--cluster",
                    choices=["entity", "entity_stream", "stream", "iid"],
                    default="entity")
    ap.add_argument("--units", default="node,window")
    ap.add_argument("--families",
                    default="main,ablation_objectives,ablation_forecast,seed_spread")
    ap.add_argument("--out", default="outputs/_ci_report/ci_report.md")
    ap.add_argument("--json", default="outputs/_ci_report/ci_report.json")
    ap.add_argument("--render-from", default=None,
                    help="re-render the markdown from an existing ci_report.json")
    args = ap.parse_args()

    if args.render_from:
        rows = json.loads(Path(args.render_from).read_text(encoding="utf-8"))
        out_md = Path(args.out)
        out_md.parent.mkdir(parents=True, exist_ok=True)
        out_md.write_text(render(rows, args), encoding="utf-8")
        print(f"[ok] re-rendered {out_md} from {args.render_from} "
              f"({len(rows)} comparisons)")
        return 0

    units = [u for u in args.units.split(",") if u.strip()]
    wanted = {f for f in args.families.split(",") if f.strip()}
    rows: list[dict] = []
    for unit in units:
        if "main" in wanted:
            got = main_table(unit, args)
            for r in got:
                r["p_holm"] = None
            if got:
                adj = holm_correct([r["p"] for r in got])
                for r, a in zip(got, adj):
                    r["p_holm"] = a
            rows += got
        if "ablation_objectives" in wanted:
            got = ablation_table(unit, OBJECTIVE_VARIANTS,
                                 "ablation_objectives", args)
            if got:
                adj = holm_correct([r["p"] for r in got])
                for r, a in zip(got, adj):
                    r["p_holm"] = a
            rows += got
        if "ablation_forecast" in wanted:
            got = ablation_table(unit, FORECAST_VARIANTS,
                                 "ablation_forecast", args)
            if got:
                adj = holm_correct([r["p"] for r in got])
                for r, a in zip(got, adj):
                    r["p_holm"] = a
            rows += got
        if "seed_spread" in wanted:
            got = seed_spread(unit, args)
            for r in got:
                r["p_holm"] = None
            rows += got

    out_md = Path(args.out)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(render(rows, args), encoding="utf-8")
    Path(args.json).write_text(json.dumps(rows, indent=1), encoding="utf-8")
    print(f"\n[ok] wrote {out_md} and {args.json} "
          f"({len(rows)} comparisons)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
