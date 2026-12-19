"""Benign-only context gate for graph/sequence/forecast experts."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.eval.bootstrap_ci import bootstrap_diff
from tools.eval.portent_seed_ci import run_dir


DAYS = [("2018-04-06", "04-06", "v4_06"),
        ("2018-04-12", "04-12", "v4_12"),
        ("2018-04-13", "04-13", "v4_13")]
STATIC_QCOLS = [
    "q_degree_current", "q_degree_context", "q_events_current",
    "q_events_context", "q_history_windows", "q_active_nodes",
    "q_context_truncated",
]
QCOLS = STATIC_QCOLS + [
    "q_graph_avail", "q_seq_avail", "q_forecast_avail", "q_cold_start",
]


def expert_evidence(frame: pd.DataFrame):
    z = np.asarray(frame.z.to_numpy().tolist(), dtype=np.float64)
    b = np.asarray(frame.b.to_numpy().tolist(), dtype=np.float64)
    graph_idx = [0] + list(range(5, z.shape[1])) if z.shape[1] >= 5 else [0]
    seq_idx = list(range(1, min(5, z.shape[1])))
    out = {}
    avail = {}
    for name, idx in (("graph", graph_idx), ("seq", seq_idx)):
        p = 2 * np.minimum(z[:, idx], 1 - z[:, idx])
        evidence = -np.log(np.maximum(p, 1e-12))
        bb = b[:, idx]
        out[name] = (evidence * bb).sum(1) / np.maximum(1, bb.sum(1))
        avail[name] = (bb.sum(1) / len(idx)).astype(float)
    out["forecast"] = frame.rcal.to_numpy(dtype=float)
    avail["forecast"] = np.isfinite(out["forecast"]).astype(float)
    return out, avail


def entity_metrics(frame: pd.DataFrame, score: np.ndarray):
    cur = frame[["entity", "label"]].copy()
    cur["score"] = score
    ent = cur.groupby("entity").agg(
        label=("label", "max"),
        score=("score", lambda x: float(np.sort(x.to_numpy())[-min(2, len(x)):].mean())),
    )
    return {
        "node_auc": float(roc_auc_score(cur.label, cur.score)),
        "node_ap": float(average_precision_score(cur.label, cur.score)),
        "entity_auc": float(roc_auc_score(ent.label, ent.score)),
        "entity_ap": float(average_precision_score(ent.label, ent.score)),
    }


def fit_gate(train: pd.DataFrame, evidence: dict[str, np.ndarray],
             avail: dict[str, np.ndarray], cols: list[str]):
    q = train[cols].to_numpy(dtype=float)
    scaler = StandardScaler().fit(q)
    q = scaler.transform(q)
    matrix = np.vstack([evidence[k][train.index] for k in ("graph", "seq", "forecast")]).T
    av = np.vstack([avail[k][train.index] for k in ("graph", "seq", "forecast")]).T
    # Standardize each expert on benign data before choosing the least-surprising
    # expert. This is used only as a benign self-supervision target.
    norm = matrix.copy()
    for j in range(3):
        good = av[:, j] > 0
        if good.any():
            med = np.nanmedian(matrix[good, j])
            iqr = np.nanpercentile(matrix[good, j], 75) - np.nanpercentile(matrix[good, j], 25)
            norm[:, j] = (matrix[:, j] - med) / max(float(iqr), 1e-6)
    masked = np.where(av > 0, norm, np.inf)
    target = masked.argmin(axis=1)
    if len(np.unique(target)) >= 2:
        gate = LogisticRegression(max_iter=500, class_weight="balanced").fit(q, target)
        return scaler, gate
    return scaler, None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--features-dir", default="outputs/_gate_features")
    ap.add_argument("--out", default="outputs/_baselines/context_gate.md")
    ap.add_argument("--json", default="outputs/_baselines/context_gate.json")
    args = ap.parse_args()
    root = Path(args.root)
    manifest = pd.read_parquet(
        root / "outputs/_baselines/common_window_entity.parquet"
    )
    manifest["entity"] = manifest.entity.str.strip().str.upper()
    stages = json.loads(
        (root / "data/processed/cadets_e3/attack_stages.json").read_text(
            encoding="utf-8"
        )
    )
    all_results = []
    for day, suffix, folder in DAYS:
        stage = [s for s in stages if suffix in s["id"]][0]
        features = pd.read_parquet(root / args.features_dir / f"CADETS-{suffix}.parquet")
        features["entity"] = features.entity.str.strip().str.upper()
        for seed in (17, 29, 41):
            path = run_dir(root / "outputs", seed, folder) / "predictions.parquet"
            frame = pd.read_parquet(path, columns=["window_idx", "entity", "z", "b", "rcal", "label"])
            frame["entity"] = frame.entity.str.strip().str.upper()
            frame = frame.merge(
                manifest[manifest.day.eq(day)][["window_idx", "entity", "label", "window_start_ns", "window_end_ns"]],
                on=["window_idx", "entity"], how="inner", suffixes=("_pred", ""),
            )
            frame = frame.merge(features[["window_idx", "entity"] + STATIC_QCOLS],
                                on=["window_idx", "entity"], how="left")
            evidence, avail = expert_evidence(frame)
            frame["q_graph_avail"] = avail["graph"]
            frame["q_seq_avail"] = avail["seq"]
            frame["q_forecast_avail"] = avail["forecast"]
            frame["q_cold_start"] = (frame["q_history_windows"] == 0).astype(float)
            attack = frame.window_start_ns.between(
                int(stage["start_ns"]), int(stage["end_ns"])
            ).to_numpy()
            train = frame[~attack]
            available_cols = [c for c in QCOLS if frame[c].notna().any()]
            scaler, gate = fit_gate(train, evidence, avail, available_cols)

            scores = {}
            scores["graph_only"] = evidence["graph"]
            scores["seq_only"] = evidence["seq"]
            scores["forecast_only"] = np.nan_to_num(evidence["forecast"], nan=0.0)
            av = np.vstack([avail["graph"], avail["seq"], avail["forecast"]]).T
            matrix = np.vstack([evidence["graph"], evidence["seq"],
                                np.nan_to_num(evidence["forecast"], nan=0.0)]).T
            scores["fixed_equal"] = (matrix * av).sum(1) / np.maximum(1, av.sum(1))
            if gate is not None:
                q = scaler.transform(frame[available_cols].fillna(0).to_numpy(dtype=float))
                probs = np.zeros((len(frame), 3))
                for idx, cls in enumerate(gate.classes_):
                    probs[:, int(cls)] = gate.predict_proba(q)[:, idx]
                scores["learned_context"] = (probs * av * matrix).sum(1) / np.maximum(
                    1e-12, (probs * av).sum(1)
                )
            else:
                scores["learned_context"] = scores["fixed_equal"]
            for method, score in scores.items():
                all_results.append({
                    "day": day, "seed": seed, "method": method,
                    **entity_metrics(frame, score),
                })
        seed_rows = [r for r in all_results if r["day"] == day]
        for seed in (17, 29, 41):
            singles = [
                r for r in seed_rows if r["seed"] == seed
                and r["method"] in ("graph_only", "seq_only", "forecast_only")
            ]
            best = max(
                singles,
                key=lambda r: r["node_auc"] + r["entity_auc"],
            )
            all_results.append({
                "day": day,
                "seed": seed,
                "method": "oracle_best_single",
                "node_auc": best["node_auc"],
                "node_ap": best["node_ap"],
                "entity_auc": best["entity_auc"],
                "entity_ap": best["entity_ap"],
            })

    detail = pd.DataFrame(all_results)
    summary = detail.groupby(["method", "day"], as_index=False).agg(
        node_auc=("node_auc", "mean"),
        node_auc_sd=("node_auc", lambda x: x.std(ddof=1)),
        node_ap=("node_ap", "mean"),
        node_ap_sd=("node_ap", lambda x: x.std(ddof=1)),
        entity_auc=("entity_auc", "mean"),
        entity_aud=("entity_auc", lambda x: x.std(ddof=1)),
        entity_ap=("entity_ap", "mean"),
        entity_ap_sd=("entity_ap", lambda x: x.std(ddof=1)),
    )
    Path(args.json).write_text(detail.to_json(orient="records", indent=1), encoding="utf-8")
    lines = [
        "# Benign-only Context Gate",
        "",
        "| Method | Day | Node AUC | Node AP | Entity top2 AUC | Entity top2 AP |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for _, r in summary.iterrows():
        lines.append(
            f"| {r.method} | {r.day} | {r.node_auc:.4f} ± {r.node_auc_sd:.4f} | "
            f"{r.node_ap:.4f} ± {r.node_ap_sd:.4f} | "
            f"{r.entity_auc:.4f} ± {r.entity_aud:.4f} | "
            f"{r.entity_ap:.4f} ± {r.entity_ap_sd:.4f} |"
        )
    Path(args.out).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[ok] wrote {args.out} and {args.json}")


if __name__ == "__main__":
    main()
