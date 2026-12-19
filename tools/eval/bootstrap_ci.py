"""Paired cluster-bootstrap confidence intervals (Section 5.6).

Compares two runs evaluated on the *same* instances (PORTENT and a
controlled variant, or two methods under the unified protocol) and reports
paired confidence intervals for

  * ranking metrics (AUPRC / AUROC), and
  * the operating point at each method's own benign-calibrated threshold
    (precision, recall, F1, MCC),

as well as the paired differences of those quantities.

Resampling unit
---------------
By default the bootstrap resamples *clusters* rather than individual
node--window instances, keeping every instance of a sampled entity together
and using the same clusters for both methods (the two methods are paired
inside every replicate). Resampling node--windows i.i.d. ignores the serial
correlation of repeated observations of the same node and therefore
understates the interval width.

``--cluster`` selects the cluster definition:

  entity         resample entities (default; keeps a node's whole trace)
  entity_stream  resample (stream, entity) pairs
  stream         resample whole streams (e.g. test days)
  iid            legacy i.i.d. resampling of analysis units

Analysis unit
-------------
``--unit`` selects what is being ranked:

  node    s_v = max_t A_{t,v} within a stream, label_v = max_t y_{t,v}
          (the paper's node-level protocol)
  node_top2
          s_v = mean of the two largest A_{t,v} within a stream
          (the paper's entity top-2 protocol)
  window  raw node--window instances

Usage (explicit pairs, two or more ``--pair`` entries):

    python tools/eval/bootstrap_ci.py \
        --pair "PORTENT:outputs/.../predictions.parquet" \
        --pair "NodeType:outputs/.../predictions.parquet" \
        --unit node --cluster entity --n-boot 1000 --out report.md

Usage (legacy tag mode over a ``runs/<dataset>_seed<seed><tag>`` layout):

    python tools/eval/bootstrap_ci.py --runs-dir runs --dataset cadets \
        --seeds 17,29,41 --pool --compare ":node_type" --compare ":seq"
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


KEY = ["window_idx", "host", "entity"]
NODE_KEYS = ["stream", "entity"]
WINDOW_KEYS = ["stream"] + KEY
LABEL = "label"
SCORE = "final_score"


# --------------------------------------------------------------------------- #
# Fast tie-aware ranking metrics: one sort per method per replicate.
# --------------------------------------------------------------------------- #
def roc_pr(y: np.ndarray, s: np.ndarray) -> tuple[float, float]:
    """Tie-aware AUROC and average precision from one descending sort.

    Reproduces ``sklearn.roc_auc_score`` and
    ``sklearn.average_precision_score`` (including tied scores) but reuses a
    single sort, which keeps the bootstrap affordable on windows with
    hundreds of thousands of units.
    """
    y = np.asarray(y, dtype=np.float64)
    s = np.asarray(s, dtype=np.float64)
    npos = float(y.sum())
    nneg = float(y.size - npos)
    if npos == 0.0 or nneg == 0.0:
        return float("nan"), float("nan")
    order = np.argsort(-s)
    ys = y[order]
    ss = s[order]
    starts = np.flatnonzero(np.concatenate(([True], ss[1:] != ss[:-1])))
    pos = np.add.reduceat(ys, starts)
    neg = np.add.reduceat(1.0 - ys, starts)
    cum_pos = np.cumsum(pos)
    cum_neg = np.cumsum(neg)
    precision = cum_pos / (cum_pos + cum_neg)
    recall = cum_pos / npos
    ap = float(np.sum(np.diff(np.concatenate(([0.0], recall))) * precision))
    # positives in a tie group beat strictly lower negatives and tie with
    # equal-score negatives (0.5 credit), as in the Mann-Whitney statistic.
    auc = float(np.sum(pos * ((nneg - cum_neg) + 0.5 * neg)) / (npos * nneg))
    return auc, ap


def self_test(n: int = 4000, seed: int = 0) -> None:
    """Check the fast metrics against scikit-learn on tied and untied data."""
    rng = np.random.default_rng(seed)
    for tied in (False, True):
        y = (rng.random(n) < 0.2).astype(int)
        s = rng.integers(0, 50, size=n).astype(float) if tied else rng.random(n)
        auc, ap = roc_pr(y, s)
        ref_auc = roc_auc_score(y, s)
        ref_ap = average_precision_score(y, s)
        assert abs(auc - ref_auc) < 1e-9, (tied, auc, ref_auc)
        assert abs(ap - ref_ap) < 1e-9, (tied, ap, ref_ap)
    print("[self-test] fast AUROC/AUPRC match scikit-learn (tied and untied)")


# --------------------------------------------------------------------------- #
# Data loading
# --------------------------------------------------------------------------- #
def load_units(path: str | Path, unit: str = "node",
               stream: str | None = None,
               score: str = SCORE, label: str = LABEL) -> pd.DataFrame:
    """Load one run's predictions at node or node--window granularity."""
    df = pd.read_parquet(
        path, columns=["window_idx", "host", "entity", score, label]
    )
    df = df.dropna(subset=[score, label])
    if stream is None:
        stream = Path(path).parent.name
    df["stream"] = stream
    if unit == "node":
        # s_v = max_t A_{t,v} over the stream; label_v = max_t y_{t,v}.
        df = (
            df.groupby(["stream", "entity"], as_index=False)
            .agg(**{score: (score, "max"), label: (label, "max")})
        )
    elif unit == "node_top2":
        grouped = df.groupby(["stream", "entity"], as_index=False)
        df = grouped.agg(
            **{
                score: (
                    score,
                    lambda x: float(
                        np.sort(x.to_numpy(dtype=np.float64))[-min(2, len(x)):].mean()
                    ),
                ),
                label: (label, "max"),
            }
        )
    elif unit != "window":
        raise ValueError(f"unknown unit: {unit!r}")
    return df


def thresholds(run_dir: str | Path) -> float | None:
    """Benign-calibrated threshold stored next to a run, if any."""
    p = Path(run_dir) / "metrics.json"
    if not p.exists():
        return None
    try:
        return float(json.loads(p.read_text(encoding="utf-8"))["threshold"])
    except (KeyError, ValueError, json.JSONDecodeError):
        return None


# --------------------------------------------------------------------------- #
# Cluster bootstrap core
# --------------------------------------------------------------------------- #
def _cluster_codes(df: pd.DataFrame, cluster: str) -> np.ndarray:
    if cluster == "iid":
        return np.arange(len(df), dtype=np.int64)
    if cluster == "entity":
        key = df["entity"].to_numpy()
    elif cluster == "entity_stream":
        key = np.array(
            [f"{s}\x1f{e}" for s, e in zip(df["stream"], df["entity"])]
        )
    elif cluster == "stream":
        key = df["stream"].to_numpy()
    else:
        raise ValueError(f"unknown cluster: {cluster!r}")
    codes, _ = pd.factorize(key, sort=False)
    return codes.astype(np.int64)


def _resample_index(starts: np.ndarray, counts: np.ndarray,
                    rng: np.random.Generator) -> np.ndarray:
    """Row positions for one cluster-level resample (with replacement)."""
    n_clusters = counts.size
    picked = rng.integers(0, n_clusters, size=n_clusters)
    cnt = counts[picked]
    total = int(cnt.sum())
    if total == 0:
        return np.empty(0, dtype=np.int64)
    offset = np.cumsum(cnt) - cnt
    return np.repeat(starts[picked] - offset, cnt) + np.arange(total)


def _threshold_vector(common: pd.DataFrame,
                      theta: float | dict[str, float] | None
                      ) -> np.ndarray | None:
    """Per-instance threshold: each stream uses its own benign-calibrated value."""
    if theta is None:
        return None
    if isinstance(theta, dict):
        missing = set(common["stream"].unique()) - set(theta)
        if missing:
            raise ValueError(f"no threshold for streams: {sorted(missing)}")
        return common["stream"].map(theta).to_numpy(dtype=np.float64)
    return np.full(len(common), float(theta), dtype=np.float64)


def _op_metrics(y: np.ndarray, s: np.ndarray,
                theta: float | np.ndarray) -> dict:
    pred = s >= theta
    pos = y.astype(bool)
    tp = float(np.sum(pred & pos))
    fp = float(np.sum(pred & ~pos))
    fn = float(np.sum(~pred & pos))
    tn = float(np.sum(~pred & ~pos))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    den = ((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)) ** 0.5
    mcc = (tp * tn - fp * fn) / den if den else 0.0
    return {"precision": precision, "recall": recall, "f1": f1, "mcc": mcc,
            "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def _ci(values: np.ndarray, alpha: float = 0.05) -> tuple[float, float]:
    if values.size == 0:
        return float("nan"), float("nan")
    lo, hi = np.percentile(values, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def bootstrap_diff(base: pd.DataFrame, alt: pd.DataFrame,
                   n_boot: int = 2000, seed: int = 0,
                   cluster: str = "entity", keys: list[str] | None = None,
                   theta_base: float | dict[str, float] | None = None,
                   theta_alt: float | dict[str, float] | None = None,
                   alpha: float = 0.05) -> dict:
    """Paired cluster bootstrap of AUPRC/AUROC and operating-point metrics.

    ``base`` and ``alt`` are per-run frames (already pooled across streams
    when pooling is wanted) that share the label column. Instances are
    joined on ``keys``; every replicate resamples clusters with replacement
    and evaluates both methods on the same resampled units.
    """
    if keys is None:
        keys = NODE_KEYS if "stream" in base.columns else KEY
    if LABEL not in base.columns:
        raise ValueError("base frame must carry the label column")
    cols = keys + [SCORE] + [LABEL]
    common = base[cols].merge(
        alt[keys + [SCORE]], on=keys, suffixes=("", "_alt")
    )
    n = len(common)
    if n == 0:
        raise ValueError("no shared instances between the two runs")
    y = common[LABEL].to_numpy(dtype=np.float64)
    score_base = common[SCORE].to_numpy(dtype=np.float64)
    score_alt = common[f"{SCORE}_alt"].to_numpy(dtype=np.float64)

    codes = _cluster_codes(common, cluster)
    order = np.argsort(codes, kind="stable")
    sorted_codes = codes[order]
    counts = np.bincount(sorted_codes).astype(np.int64)
    starts = np.concatenate(([0], np.cumsum(counts)[:-1])).astype(np.int64)
    n_clusters = int(counts.size)

    auc_b, ap_b = roc_pr(y, score_base)
    auc_a, ap_a = roc_pr(y, score_alt)
    theta_base_vec = _threshold_vector(common, theta_base)
    theta_alt_vec = _threshold_vector(common, theta_alt)
    op_b = (_op_metrics(y, score_base, theta_base_vec)
            if theta_base_vec is not None else None)
    op_a = (_op_metrics(y, score_alt, theta_alt_vec)
            if theta_alt_vec is not None else None)

    rng = np.random.default_rng(seed)
    auc_b_boot, auc_a_boot = [], []
    ap_b_boot, ap_a_boot = [], []
    op_b_boot: dict[str, list[float]] = {}
    op_a_boot: dict[str, list[float]] = {}
    used = 0
    for _ in range(n_boot):
        idx = order[_resample_index(starts, counts, rng)]
        yy = y[idx]
        if yy.sum() == 0 or yy.sum() == len(yy):
            continue          # degenerate replicate: no positives or no negatives
        used += 1
        sb, sa = score_base[idx], score_alt[idx]
        a_b, p_b = roc_pr(yy, sb)
        a_a, p_a = roc_pr(yy, sa)
        auc_b_boot.append(a_b)
        auc_a_boot.append(a_a)
        ap_b_boot.append(p_b)
        ap_a_boot.append(p_a)
        if op_b is not None:
            ob = _op_metrics(yy, sb, theta_base_vec[idx])
            oa = _op_metrics(yy, sa, theta_alt_vec[idx])
            for k, v in ob.items():
                op_b_boot.setdefault(k, []).append(v)
            for k, v in oa.items():
                op_a_boot.setdefault(k, []).append(v)

    ap_b_boot = np.asarray(ap_b_boot)
    ap_a_boot = np.asarray(ap_a_boot)
    auc_b_boot = np.asarray(auc_b_boot)
    auc_a_boot = np.asarray(auc_a_boot)
    d_ap = ap_a_boot - ap_b_boot
    d_auc = auc_a_boot - auc_b_boot

    result: dict = {
        "n_instances": int(n),
        "n_clusters": n_clusters,
        "n_positive": int(y.sum()),
        "cluster": cluster,
        "n_boot": n_boot,
        "n_boot_used": used,
        "base_auprc": float(ap_b),
        "base_auprc_ci": _ci(ap_b_boot, alpha),
        "alt_auprc": float(ap_a),
        "alt_auprc_ci": _ci(ap_a_boot, alpha),
        "auprc_diff": float(ap_a - ap_b),
        "auprc_diff_ci": _ci(d_ap, alpha),
        "auprc_boot_mean": float(np.mean(d_ap)) if d_ap.size else float("nan"),
        "base_auroc": float(auc_b),
        "base_auroc_ci": _ci(auc_b_boot, alpha),
        "alt_auroc": float(auc_a),
        "alt_auroc_ci": _ci(auc_a_boot, alpha),
        "auroc_diff": float(auc_a - auc_b),
        "auroc_diff_ci": _ci(d_auc, alpha),
        "auroc_boot_mean": float(np.mean(d_auc)) if d_auc.size else float("nan"),
        # legacy field names kept for tools/tests that consumed the old API
        "base_auprc_legacy": float(ap_b),
        "alt_auprc_legacy": float(ap_a),
        "auprc_ci": _ci(d_ap, alpha),
        "auroc_ci": _ci(d_auc, alpha),
    }
    if d_ap.size:
        p = 2.0 * min(float((d_ap <= 0).mean()), float((d_ap >= 0).mean()))
        result["p"] = float(min(1.0, p))
        p_auc = 2.0 * min(float((d_auc <= 0).mean()), float((d_auc >= 0).mean()))
        result["p_auroc"] = float(min(1.0, p_auc))
    else:
        result["p"] = float("nan")
        result["p_auroc"] = float("nan")

    if op_b is not None and op_a is not None:
        def _op_block(point: dict, boot: dict[str, list[float]]) -> dict:
            out = {k: float(v) for k, v in point.items()}
            for k, vals in boot.items():
                out[f"{k}_ci"] = _ci(np.asarray(vals), alpha)
            return out

        result["op_base"] = _op_block(op_b, op_b_boot)
        result["op_alt"] = _op_block(op_a, op_a_boot)
        result["op_diff"] = {}
        for k in ("precision", "recall", "f1", "mcc"):
            if k in op_b_boot and k in op_a_boot:
                d = np.asarray(op_a_boot[k]) - np.asarray(op_b_boot[k])
                result["op_diff"][k] = {
                    "diff": float(op_a[k] - op_b[k]),
                    "ci": _ci(d, alpha),
                    "p": float(min(1.0, 2.0 * min(
                        float((d <= 0).mean()), float((d >= 0).mean())
                    ))) if d.size else float("nan"),
                }
        result["theta_base"] = (theta_base if not isinstance(theta_base, dict)
                                else {k: float(v) for k, v in theta_base.items()})
        result["theta_alt"] = (theta_alt if not isinstance(theta_alt, dict)
                               else {k: float(v) for k, v in theta_alt.items()})
    return result


def holm_correct(pvals: list[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values (Section 5.6)."""
    m = len(pvals)
    order = sorted(range(m), key=lambda i: (np.isnan(pvals[i]), pvals[i]))
    adjusted = [0.0] * m
    for rank, i in enumerate(order):
        prev = adjusted[order[rank - 1]] if rank > 0 else 0.0
        adjusted[i] = max((m - rank) * pvals[i], prev)
    return [min(1.0, v) for v in adjusted]


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _fmt_ci(ci) -> str:
    return f"[{ci[0]:+.4f}, {ci[1]:+.4f}]"


def _pairs_mode(args) -> int:
    specs = [s.split(":", 1) for s in args.pair]
    if len(specs) < 2:
        raise SystemExit("--pair needs at least two label:path entries")
    frames = {}
    auto_theta: dict[str, dict[str, float]] = {}
    for label, path in specs:
        stream = Path(path).parent.name
        frames[label] = load_units(path, args.unit, stream=stream)
        t = thresholds(Path(path).parent)
        if t is not None:
            auto_theta[label] = {stream: t}
        print(f"[load] {label:24s} unit={args.unit} n={len(frames[label])} "
              f"({path})")
    labels = [label for label, _ in specs]
    ref = labels[0]
    rows = []
    for label in labels[1:]:
        res = bootstrap_diff(
            frames[ref], frames[label],
            n_boot=args.n_boot, seed=args.seed, cluster=args.cluster,
            keys=NODE_KEYS if args.unit in ("node", "node_top2") else WINDOW_KEYS,
            theta_base=args.theta.get(ref, auto_theta.get(ref)),
            theta_alt=args.theta.get(label, auto_theta.get(label)),
        )
        res["comparison"] = f"{ref} vs {label}"
        res["family"] = args.family
        rows.append(res)
    if args.holm:
        adj = holm_correct([r["p"] for r in rows])
        for r, a in zip(rows, adj):
            r["p_holm"] = a
    lines = [f"# Paired cluster bootstrap ({args.cluster} clusters, "
             f"unit={args.unit}, n_boot={args.n_boot})", "",
             "| Comparison | n | clusters | AUPRC base | AUPRC alt | "
             "ΔAUPRC [95% CI] | ΔAUROC [95% CI] | p |",
             "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(
            f"| {r['comparison']} | {r['n_instances']} | {r['n_clusters']} | "
            f"{r['base_auprc']:.4f} | {r['alt_auprc']:.4f} | "
            f"{r['auprc_diff']:+.4f} {_fmt_ci(r['auprc_diff_ci'])} | "
            f"{r['auroc_diff']:+.4f} {_fmt_ci(r['auroc_diff_ci'])} | "
            f"{r['p']:.4f} |"
        )
    table = "\n".join(lines)
    print(table)
    if args.out:
        Path(args.out).write_text(table + "\n", encoding="utf-8")
        print(f"[ok] wrote {args.out}")
    if args.json:
        Path(args.json).write_text(json.dumps(rows, indent=1), encoding="utf-8")
        print(f"[ok] wrote {args.json}")
    return 0


def _legacy_mode(args) -> int:
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    runs_dir = Path(args.runs_dir)
    results = []
    for spec in args.compare:
        a_tag, b_tag = spec.split("|")
        if args.pool:
            frames = []
            for seed in seeds:
                a = load_units(
                    runs_dir / f"{args.dataset}_seed{seed}{a_tag}"
                    / "predictions.parquet", "window",
                    stream=f"seed{seed}",
                )
                b = load_units(
                    runs_dir / f"{args.dataset}_seed{seed}{b_tag}"
                    / "predictions.parquet", "window",
                    stream=f"seed{seed}",
                )
                frames.append((a, b))
            pooled = [
                pd.concat([f[i] for f in frames], ignore_index=True)
                for i in (0, 1)
            ]
            res = bootstrap_diff(
                pooled[0], pooled[1], n_boot=args.n_boot,
                seed=sum(seeds) % (2 ** 31), cluster=args.cluster,
            )
            res["pooled"] = True
            res["comparison"] = f"{a_tag or 'default'} vs {b_tag or 'default'}"
            results.append(res)
        else:
            for seed in seeds:
                a = load_units(
                    runs_dir / f"{args.dataset}_seed{seed}{a_tag}"
                    / "predictions.parquet", "window",
                )
                b = load_units(
                    runs_dir / f"{args.dataset}_seed{seed}{b_tag}"
                    / "predictions.parquet", "window",
                )
                res = bootstrap_diff(a, b, n_boot=args.n_boot, seed=seed,
                                     cluster=args.cluster)
                res["seed"] = seed
                res["pooled"] = False
                res["comparison"] = f"{a_tag or 'default'} vs {b_tag or 'default'}"
                results.append(res)

    unique = sorted({r["comparison"] for r in results})
    p_by_group = {c: [r["p"] for r in results if r["comparison"] == c]
                  for c in unique}
    adj = holm_correct([p_by_group[c][0] for c in unique])
    adj_map = dict(zip(unique, adj))
    print(f"# Paired cluster bootstrap ({args.dataset}, seeds={args.seeds}, "
          f"cluster={args.cluster}, n_boot={args.n_boot})\n")
    print("| Comparison | n | clusters | ΔAUPRC [95% CI] | ΔAUROC [95% CI] | "
          "p | p (Holm) |")
    print("|---|---|---|---|---|---|---|")
    for r in results:
        scope = " (pooled)" if r["pooled"] else f" (seed {r['seed']})"
        print(f"| {r['comparison']}{scope} | {r['n_instances']} | "
              f"{r['n_clusters']} | {r['auprc_diff']:+.4f} "
              f"{_fmt_ci(r['auprc_diff_ci'])} | {r['auroc_diff']:+.4f} "
              f"{_fmt_ci(r['auroc_diff_ci'])} | {r['p']:.4f} | "
              f"{adj_map[r['comparison']]:.4f} |")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pair", action="append", default=[],
                    help="label:predictions.parquet (repeat; first is the reference)")
    ap.add_argument("--unit", choices=["node", "node_top2", "window"], default="node")
    ap.add_argument("--cluster",
                    choices=["entity", "entity_stream", "stream", "iid"],
                    default="entity")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--theta", action="append", default=[],
                    help="label:threshold (repeat) for operating-point CIs")
    ap.add_argument("--family", default="")
    ap.add_argument("--holm", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("--json", default=None)
    ap.add_argument("--self-test", action="store_true")
    # legacy mode
    ap.add_argument("--runs-dir", default="runs")
    ap.add_argument("--dataset", default=None)
    ap.add_argument("--seeds", default="17,29,41,53,67")
    ap.add_argument("--compare", action="append", default=[])
    ap.add_argument("--pool", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        self_test()
        return 0
    args.theta = dict(s.split(":", 1) for s in args.theta)
    args.theta = {k: float(v) for k, v in args.theta.items()}
    if args.pair:
        return _pairs_mode(args)
    if args.dataset and args.compare:
        return _legacy_mode(args)
    ap.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
