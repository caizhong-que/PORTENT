"""Strict benign-only context gate for graph/sequence/forecast experts.

The gate and expert calibration are fitted only on benign calibration windows.
Test labels are used only after every score has been produced.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.eval.train_context_gate import (
    QCOLS,
    STATIC_QCOLS,
    entity_metrics,
    expert_evidence,
    fit_gate,
)
from src.models.state import midrank_ecdf


DAYS = (
    ("2018-04-06", "04-06", "v4_06"),
    ("2018-04-12", "04-12", "v4_12"),
    ("2018-04-13", "04-13", "v4_13"),
)
GATE_PARTITIONS = ("comp_cal", "trend_train")
CONFORMAL_PARTITIONS = ("residual_ref", "score_cal")
EXPERTS = ("graph", "seq", "forecast")


def _context_keys(frame: pd.DataFrame) -> np.ndarray:
    hist = frame.q_history_windows.fillna(0).to_numpy(dtype=float)
    degree = frame.q_degree_context.fillna(0).to_numpy(dtype=float)
    active = frame.q_active_nodes.fillna(0).to_numpy(dtype=float)
    trunc = frame.q_context_truncated.fillna(0).to_numpy(dtype=float) > 0
    hist_bin = np.digitize(hist, [1.0, 5.0])
    degree_bin = np.digitize(degree, [8.0, 64.0])
    active_bin = np.digitize(active, [32.0, 128.0])
    return (
        hist_bin * 100 + degree_bin * 10 + active_bin
        + trunc.astype(int) * 1000
    )


def _tail_surprise(values: np.ndarray, ref: np.ndarray) -> np.ndarray:
    ref = np.asarray(ref, dtype=float)
    ref = ref[np.isfinite(ref)]
    if ref.size == 0:
        return np.zeros_like(values, dtype=float)
    # All expert evidence is oriented so that larger means more anomalous.
    # The upper mid-rank tail is the complement of Eq. (7); this preserves
    # tie multiplicity at the reference maximum.
    z = midrank_ecdf(ref, values)
    right = 1.0 - z
    return np.where(
        np.isfinite(right),
        -np.log(np.maximum(right, 1e-12)),
        0.0,
    )


def _calibrate_context(
    values: np.ndarray,
    frame: pd.DataFrame,
    ref_values: np.ndarray,
    ref_frame: pd.DataFrame,
    min_bin: int = 40,
) -> tuple[np.ndarray, dict]:
    target_keys = _context_keys(frame)
    ref_keys = _context_keys(ref_frame)
    out = np.zeros_like(values, dtype=float)
    global_ref = ref_values[np.isfinite(ref_values)]
    covered = np.zeros(len(values), dtype=bool)
    used_bins = 0
    for key in np.unique(target_keys):
        target = target_keys == key
        ref_mask = ref_keys == key
        ref = ref_values[ref_mask & np.isfinite(ref_values)]
        if ref.size >= min_bin:
            out[target] = _tail_surprise(values[target], ref)
            covered[target] = True
            used_bins += 1
    out[~covered] = _tail_surprise(values[~covered], global_ref)
    return out, {
        "bins": int(np.unique(target_keys).size),
        "used_bins": int(used_bins),
        "fallback_rows": int((~covered).sum()),
    }


def _calibrate_global(
    values: np.ndarray,
    ref_values: np.ndarray,
) -> tuple[np.ndarray, dict]:
    finite_ref = ref_values[np.isfinite(ref_values)]
    out = _tail_surprise(values, finite_ref)
    out[~np.isfinite(values)] = 0.0
    return out, {
        "bins": 1,
        "used_bins": 1,
        "fallback_rows": int((~np.isfinite(values)).sum()),
    }


def _load_benign(path: Path) -> pd.DataFrame:
    frame = pd.read_parquet(path)
    frame = frame.reset_index(drop=True)
    frame["entity"] = frame.entity.astype(str).str.strip().str.upper()
    return frame


def _load_test(root: Path, day_suffix: str, seed: int,
               features_dir: Path) -> pd.DataFrame:
    pred = root / "outputs" / f"v4_{day_suffix[-2:]}" / (
        f"cadets_seed{seed}_flashrt_rep/predictions.parquet"
    )
    frame = pd.read_parquet(
        pred, columns=[
            "window_idx", "entity", "z", "b", "rcal", "label"
        ]
    ).reset_index(drop=True)
    frame["entity"] = frame.entity.astype(str).str.strip().str.upper()
    q = pd.read_parquet(
        features_dir / f"CADETS-{day_suffix}.parquet",
        columns=["window_idx", "entity"] + STATIC_QCOLS,
    )
    q["entity"] = q.entity.astype(str).str.strip().str.upper()
    return frame.merge(q, on=["window_idx", "entity"], how="left")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--features-dir", default="outputs/_gate_features")
    ap.add_argument("--seeds", default="17")
    ap.add_argument("--conformal-modes", default="global,context")
    ap.add_argument("--out", default="outputs/_baselines/context_gate_benign.md")
    ap.add_argument("--json", default="outputs/_baselines/context_gate_benign.json")
    args = ap.parse_args()
    root = Path(args.root)
    features_dir = root / args.features_dir
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    conformal_modes = [
        x.strip() for x in args.conformal_modes.split(",") if x.strip()
    ]

    rows = []
    score_rows = []
    for _, suffix, _ in DAYS:
        for seed in seeds:
            benign_path = features_dir / f"CADETS-{suffix}-seed{seed}-benign.parquet"
            if not benign_path.exists():
                print(f"[skip] missing {benign_path}")
                continue
            benign = _load_benign(benign_path)
            gate_fit = benign[
                benign.partition.isin(GATE_PARTITIONS)
            ].reset_index(drop=True)
            conf = benign[
                benign.partition.isin(CONFORMAL_PARTITIONS)
            ].reset_index(drop=True)
            test = _load_test(root, suffix, seed, features_dir).reset_index(
                drop=True
            )

            be, bav = expert_evidence(benign)
            gfit_ev = {k: v[benign.partition.isin(GATE_PARTITIONS).to_numpy()]
                       for k, v in be.items()}
            conf_mask = benign.partition.isin(CONFORMAL_PARTITIONS).to_numpy()
            conf_ev = {k: v[conf_mask] for k, v in be.items()}
            gfit_av = {k: v[benign.partition.isin(GATE_PARTITIONS).to_numpy()]
                       for k, v in bav.items()}

            available_cols = [
                c for c in QCOLS if c in benign.columns
                and benign[c].notna().any()
            ]
            scaler, gate = fit_gate(
                gate_fit, gfit_ev, gfit_av, available_cols
            )

            te, tav = expert_evidence(test)
            test["q_graph_avail"] = tav["graph"]
            test["q_seq_avail"] = tav["seq"]
            test["q_forecast_avail"] = tav["forecast"]
            test["q_cold_start"] = (
                test["q_history_windows"].fillna(0) == 0
            ).astype(float)
            q_test = scaler.transform(
                test[available_cols].fillna(0).to_numpy(dtype=float)
            )
            probabilities = np.zeros((len(test), 3))
            if gate is not None:
                for idx, cls in enumerate(gate.classes_):
                    probabilities[:, int(cls)] = gate.predict_proba(q_test)[:, idx]
            else:
                probabilities[:] = 1.0 / 3.0
            availability = np.vstack([tav[e] for e in EXPERTS]).T
            for conformal_mode in conformal_modes:
                cal_test = {}
                cal_info = {}
                for expert in EXPERTS:
                    if conformal_mode == "global":
                        cal_test[expert], cal_info[expert] = (
                            _calibrate_global(te[expert], conf_ev[expert])
                        )
                    else:
                        cal_test[expert], cal_info[expert] = (
                            _calibrate_context(
                                te[expert], test, conf_ev[expert], conf
                            )
                        )
                evidence_matrix = np.vstack(
                    [cal_test[e] for e in EXPERTS]
                ).T
                scores = {
                    "graph_only": evidence_matrix[:, 0],
                    "seq_only": evidence_matrix[:, 1],
                    "forecast_only": evidence_matrix[:, 2],
                    "fixed_equal": (
                        evidence_matrix * availability
                    ).sum(1) / np.maximum(1.0, availability.sum(1)),
                    "availability_gate": evidence_matrix[
                        np.arange(len(test)), availability.argmax(1)
                    ],
                    "learned_context": (
                        probabilities * availability * evidence_matrix
                    ).sum(1) / np.maximum(
                        1e-12, (probabilities * availability).sum(1)
                    ),
                }
                for method, score in scores.items():
                    rows.append({
                        "day": suffix,
                        "seed": seed,
                        "conformal_mode": conformal_mode,
                        "method": method,
                        **entity_metrics(test, score),
                    })
                    score_rows.append(pd.DataFrame({
                        "day": suffix,
                        "seed": seed,
                        "conformal_mode": conformal_mode,
                        "method": method,
                        "window_idx": test.window_idx.to_numpy(),
                        "entity": test.entity.to_numpy(),
                        "label": test.label.to_numpy(),
                        "final_score": np.asarray(score, dtype=float),
                    }))
                single = [
                    r for r in rows
                    if r["day"] == suffix
                    and r["seed"] == seed
                    and r["conformal_mode"] == conformal_mode
                    and r["method"] in EXPERTS_NAMES
                ]
                best = max(
                    single, key=lambda r: r["node_auc"] + r["entity_auc"]
                )
                rows.append({
                    "day": suffix,
                    "seed": seed,
                    "conformal_mode": conformal_mode,
                    "method": "oracle_best_single",
                    "node_auc": best["node_auc"],
                    "node_ap": best["node_ap"],
                    "entity_auc": best["entity_auc"],
                    "entity_ap": best["entity_ap"],
                })
                for expert, info in cal_info.items():
                    print(
                        f"  conformal[{conformal_mode}/{expert}]={info}"
                    )
            print(
                f"[{suffix} seed{seed}] benign={len(benign)} "
                f"gate_fit={len(gate_fit)} conformal={len(conf)} "
                f"test={len(test)}"
            )

    detail = pd.DataFrame(rows)
    out = root / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    if detail.empty:
        raise SystemExit("no benign evidence files matched")
    out.write_text(
        json.dumps(detail.to_dict(orient="records"), indent=1),
        encoding="utf-8",
    )
    lines = [
        "# Benign-only context gate",
        "",
        "| Day | Seed | Conformal | Method | Node AUC | Node AP | Entity AUC | Entity AP |",
        "|---|---:|---|---|---:|---:|---:|---:|",
    ]
    for _, r in detail.sort_values(
        ["day", "seed", "conformal_mode", "method"]
    ).iterrows():
        lines.append(
            f"| {r.day} | {r.seed} | {r.conformal_mode} | {r.method} | "
            f"{r.node_auc:.4f} | {r.node_ap:.4f} | "
            f"{r.entity_auc:.4f} | {r.entity_ap:.4f} |"
        )
    out.with_suffix(".md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    pd.concat(score_rows, ignore_index=True).to_parquet(
        out.with_name(out.stem + "_scores.parquet"), index=False
    )
    print(f"[ok] wrote {out.with_suffix('.md')}")


EXPERTS_NAMES = ("graph_only", "seq_only", "forecast_only")


if __name__ == "__main__":
    main()
