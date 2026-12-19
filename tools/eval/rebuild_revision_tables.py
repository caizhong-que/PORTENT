"""Rebuild revision tables from the frozen revision predictions.

The script uses only saved predictions and labels. It does not retrain and it
does not choose thresholds from attack labels.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


DAYS = (("06", "2018-04-06"), ("12", "2018-04-12"),
        ("13", "2018-04-13"))
SEEDS = (17, 29, 41)
ETAS = (1e-4, 1e-3, 1e-2)
TOPK = (10, 20, 50, 100)
SEMANTIC_N = 9
CUMULATIVE_N = 6


def run_dir(root: Path, day: str, seed: int, tag: str) -> Path:
    return root / "outputs" / f"v4_{day}" / f"cadets_seed{seed}_{tag}"


def entity_top2(frame: pd.DataFrame, score: np.ndarray) -> pd.DataFrame:
    cur = frame[["entity", "label"]].copy()
    cur["score"] = np.asarray(score, dtype=float)
    return cur.groupby("entity", as_index=False).agg(
        label=("label", "max"),
        score=(
            "score",
            lambda x: float(
                np.sort(x.to_numpy(dtype=float))[-min(2, len(x)):].mean()
            ),
        ),
    )


def ranking(frame: pd.DataFrame, score: np.ndarray) -> dict:
    y = frame.label.to_numpy(dtype=int)
    ent = entity_top2(frame, score)
    positive_ranks = np.flatnonzero(y[np.argsort(-np.asarray(score))] == 1)
    adp = 1.0 / float(positive_ranks[0] + 1) if positive_ranks.size else 0.0
    return {
        "node_auc": float(roc_auc_score(y, score)),
        "node_ap": float(average_precision_score(y, score)),
        "entity_top2_auc": float(roc_auc_score(ent.label, ent.score)),
        "entity_top2_ap": float(average_precision_score(ent.label, ent.score)),
        "adp": adp,
        "top100_positive": int(y[np.argsort(-np.asarray(score))[:100]].sum()),
    }


def fisher_score(z_values, indices: list[int]) -> np.ndarray:
    z = np.asarray(z_values, dtype=float)
    if len(indices) == 0:
        return np.full(len(z), np.nan, dtype=float)
    selected = z[:, indices]
    p = 2.0 * np.minimum(selected, 1.0 - selected)
    return -np.log(np.maximum(p, 1e-12)).sum(axis=1) / len(indices)


def mix_forecast(base: np.ndarray, residual: np.ndarray,
                 alpha: float) -> np.ndarray:
    out = np.asarray(base, dtype=float).copy()
    eligible = np.isfinite(residual)
    out[eligible] = (
        alpha * out[eligible] + (1.0 - alpha) * residual[eligible]
    )
    return out


def component_scores(frame: pd.DataFrame, family: str) -> np.ndarray:
    z = np.stack(frame.z.map(lambda x: np.asarray(x, dtype=float)))
    if z.shape[1] != 4 + SEMANTIC_N + CUMULATIVE_N:
        raise ValueError(f"unexpected seq_graph state width {z.shape[1]}")
    seq = [0, 1, 2]
    graph = [3]
    semantic = list(range(4, 4 + SEMANTIC_N))
    cumulative = list(range(4 + SEMANTIC_N, z.shape[1]))
    if family == "Seq":
        indices = seq + semantic + cumulative
    elif family == "Graph":
        indices = graph + semantic + cumulative
    elif family == "Seq+Graph":
        indices = seq + graph + semantic + cumulative
    else:
        raise ValueError(family)
    return fisher_score(z, indices)


def four_way(root: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    for day, day_label in DAYS:
        for seed in SEEDS:
            graph_dir = run_dir(root, day, seed, "graph")
            full_dir = run_dir(root, day, seed, "flashrt_rep")
            graph_path = graph_dir / "predictions.parquet"
            full_path = full_dir / "predictions.parquet"
            if not graph_path.exists() or not full_path.exists():
                continue
            cols = ["window_idx", "entity", "label", "base_score", "rcal"]
            graph = pd.read_parquet(graph_path, columns=cols)
            full = pd.read_parquet(full_path, columns=cols)
            for frame in (graph, full):
                frame["entity"] = (
                    frame.entity.astype(str).str.strip().str.upper()
                )
            frame = graph.merge(
                full,
                on=["window_idx", "entity"],
                suffixes=("_graph", "_full"),
                how="inner",
                validate="one_to_one",
            )
            base_specs = {
                "Graph": frame.base_score_graph.to_numpy(dtype=float),
                "Complete state": frame.base_score_full.to_numpy(dtype=float),
            }
            for method, score in base_specs.items():
                label = (
                    frame.label_graph.to_numpy()
                    if method == "Graph"
                    else frame.label_full.to_numpy()
                )
                ranking_frame = pd.DataFrame({
                    "entity": frame.entity,
                    "label": label,
                })
                rows.append({
                    "method": method, "day": day_label, "seed": seed,
                    "alpha": 1.0, **ranking(ranking_frame, score),
                })
            for method, base_col, residual_col, label_col in (
                ("Graph+Forecast", "base_score_graph", "rcal_graph",
                 "label_graph"),
                ("Complete state+Forecast", "base_score_full", "rcal_full",
                 "label_full"),
            ):
                mixed = mix_forecast(
                    frame[base_col].to_numpy(dtype=float),
                    frame[residual_col].to_numpy(dtype=float),
                    alpha=0.5,
                )
                ranking_frame = pd.DataFrame({
                    "entity": frame.entity,
                    "label": frame[label_col].to_numpy(),
                })
                rows.append({
                    "method": method, "day": day_label, "seed": seed,
                    "alpha": 0.5, **ranking(ranking_frame, mixed),
                })
            nt_path = (
                root / "outputs" / f"cadets_attack{day}_15s_full"
                / f"cadets_seed{seed}_node_type_fnone"
                / "predictions.parquet"
            )
            if nt_path.exists():
                nt = pd.read_parquet(
                    nt_path,
                    columns=["window_idx", "entity", "final_score", "label"],
                )
                nt["entity"] = nt.entity.astype(str).str.strip().str.upper()
                nt = frame[["window_idx", "entity"]].merge(
                    nt, on=["window_idx", "entity"], how="left",
                    validate="one_to_one",
                )
                if nt.label.isna().any():
                    raise ValueError(
                        f"missing NodeType keys for {day}/seed{seed}"
                    )
                rows.append({
                    "method": "NodeType", "day": day_label, "seed": seed,
                    "alpha": 1.0,
                    **ranking(nt, nt.final_score.to_numpy(dtype=float)),
                })
    detail = pd.DataFrame(rows)
    if detail.empty:
        return detail, detail
    summary = (
        detail.groupby(["method", "day"], as_index=False)
        .agg(
            seeds=("seed", "nunique"),
            alpha=("alpha", "first"),
            node_auc=("node_auc", "mean"),
            node_auc_sd=("node_auc", lambda x: x.std(ddof=1)),
            node_ap=("node_ap", "mean"),
            node_ap_sd=("node_ap", lambda x: x.std(ddof=1)),
            entity_top2_auc=("entity_top2_auc", "mean"),
            entity_top2_auc_sd=("entity_top2_auc", lambda x: x.std(ddof=1)),
            entity_top2_ap=("entity_top2_ap", "mean"),
            entity_top2_ap_sd=("entity_top2_ap", lambda x: x.std(ddof=1)),
            adp=("adp", "mean"),
            adp_sd=("adp", lambda x: x.std(ddof=1)),
            top100_positive=("top100_positive", "mean"),
        )
    )
    return detail, summary


def load_manifest(root: Path) -> pd.DataFrame:
    return pd.read_parquet(root / "outputs/_baselines/common_window_entity.parquet")


def join_scores(root: Path, manifest: pd.DataFrame, day: str,
                seed: int, tag: str) -> pd.DataFrame:
    path = run_dir(root, day, seed, tag) / "predictions.parquet"
    frame = pd.read_parquet(
        path,
        columns=["window_idx", "entity", "final_score",
                 "label"],
    )
    cal_path_columns = pd.read_parquet(path).columns
    if "final_score_cal" in cal_path_columns:
        frame["final_score_cal"] = pd.read_parquet(
            path, columns=["final_score_cal"]
        ).final_score_cal.to_numpy()
    else:
        frame["final_score_cal"] = np.nan
    frame["entity"] = frame.entity.astype(str).str.strip().str.upper()
    day_label = f"2018-04-{day}"
    cur = manifest[manifest.day.eq(day_label)].drop(columns="label").merge(
        frame[["window_idx", "entity", "final_score",
               "final_score_cal", "label"]],
        on=["window_idx", "entity"],
        how="left",
        validate="one_to_one",
    )
    if cur.label.isna().any():
        raise ValueError(f"missing {tag} keys for {day}/seed{seed}")
    cur["seed"] = seed
    cur["day_key"] = day
    return cur


def confusion_table(root: Path, manifest: pd.DataFrame) -> pd.DataFrame:
    rows = []
    tag_methods = (
        ("flashrt_rep", "PORTENT"),
        ("graph", "Graph"),
        (None, "NodeType"),
    )
    for day, _ in DAYS:
        for seed in SEEDS:
            for tag, method in tag_methods:
                if tag is None:
                    directory = (
                        root / "outputs" / f"cadets_attack{day}_15s_full"
                        / f"cadets_seed{seed}_node_type_fnone"
                    )
                    frame = pd.read_parquet(
                        directory / "predictions.parquet",
                        columns=["window_idx", "entity", "final_score", "label"],
                    )
                    frame["entity"] = (
                        frame.entity.astype(str).str.strip().str.upper()
                    )
                    cur = manifest[manifest.day.eq(f"2018-04-{day}")].drop(
                        columns="label"
                    ).merge(
                        frame, on=["window_idx", "entity"],
                        how="left", validate="one_to_one",
                    )
                    if cur.label.isna().any():
                        raise ValueError(
                            f"missing NodeType keys for {day}/seed{seed}"
                        )
                else:
                    directory = run_dir(root, day, seed, tag)
                    cur = join_scores(root, manifest, day, seed, tag)
                theta = threshold_for(directory)
                op = op_counts(
                    cur.label.to_numpy(),
                    cur.final_score.to_numpy(),
                    theta,
                )
                stage_hit = bool(
                    ((cur.final_score > theta) & cur.label.eq(1)).any()
                )
                rows.append({
                    "method": method, "day": f"2018-04-{day}",
                    "seed": seed, "threshold": theta,
                    "stage_detected": int(stage_hit), **op,
                })
    detail = pd.DataFrame(rows)
    summary = (
        detail.groupby(["method", "day"], as_index=False)
        .agg(
            seeds=("seed", "nunique"),
            tp=("tp", "mean"),
            tp_sd=("tp", lambda x: x.std(ddof=1)),
            fp=("fp", "mean"),
            fp_sd=("fp", lambda x: x.std(ddof=1)),
            fn=("fn", "mean"),
            fn_sd=("fn", lambda x: x.std(ddof=1)),
            precision=("precision", "mean"),
            recall=("recall", "mean"),
            f1=("f1", "mean"),
            mcc=("mcc", "mean"),
            stage_detected=("stage_detected", "sum"),
        )
    )
    return detail, summary


def op_counts(labels: np.ndarray, scores: np.ndarray,
              threshold: float) -> dict:
    pred = np.asarray(scores) > float(threshold)
    y = np.asarray(labels, dtype=bool)
    tp = int((pred & y).sum())
    fp = int((pred & ~y).sum())
    fn = int((~pred & y).sum())
    tn = int((~pred & ~y).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = (2 * precision * recall / (precision + recall)
          if precision + recall else 0.0)
    den = ((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)) ** 0.5
    mcc = (tp * tn - fp * fn) / den if den else 0.0
    return {
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": precision, "recall": recall, "f1": f1, "mcc": mcc,
        "alerts": int(pred.sum()),
    }


def eta_tables(root: Path, manifest: pd.DataFrame):
    detail = []
    for day, _ in DAYS:
        for seed in SEEDS:
            for tag, method in (("flashrt_rep", "Complete state"),
                                ("graph", "Graph")):
                cur = join_scores(root, manifest, day, seed, tag)
                for eta in ETAS:
                    # final_score_cal is the benign empirical CDF value, so
                    # the benign target-FPR threshold is 1-eta.
                    row = {
                        "method": method, "day": f"2018-04-{day}",
                        "seed": seed, "eta": eta,
                        **op_counts(
                            cur.label.to_numpy(),
                            cur.final_score_cal.to_numpy(),
                            1.0 - eta,
                        ),
                    }
                    detail.append(row)
    detail = pd.DataFrame(detail)
    summary = (
        detail.groupby(["method", "day", "eta"], as_index=False)
        .agg(
            seeds=("seed", "nunique"),
            tp=("tp", "mean"),
            tp_sd=("tp", lambda x: x.std(ddof=1)),
            fp=("fp", "mean"),
            fp_sd=("fp", lambda x: x.std(ddof=1)),
            fn=("fn", "mean"),
            fn_sd=("fn", lambda x: x.std(ddof=1)),
            precision=("precision", "mean"),
            recall=("recall", "mean"),
            f1=("f1", "mean"),
            mcc=("mcc", "mean"),
        )
    )
    return detail, summary


def threshold_for(run_path: Path) -> float:
    data = json.loads((run_path / "metrics.json").read_text(encoding="utf-8"))
    return float(data["threshold"])


def topk_tables(root: Path, manifest: pd.DataFrame,
                stages: list[dict]):
    detail = []
    for day, _ in DAYS:
        day_label = f"2018-04-{day}"
        stage = next(s for s in stages if day_label in s["id"])
        start = int(stage["start_ns"])
        end = int(stage["end_ns"])
        for seed in SEEDS:
            for tag, method in (("flashrt_rep", "Complete state"),
                                ("graph", "Graph")):
                directory = run_dir(root, day, seed, tag)
                cur = join_scores(root, manifest, day, seed, tag)
                theta = threshold_for(directory)
                alert = cur.final_score.to_numpy() > theta
                valid = (
                    alert
                    & cur.label.eq(1)
                    & cur.window_end_ns.ge(start)
                    & cur.window_end_ns.le(end)
                )
                threshold_delay = (
                    float((cur.loc[valid, "window_end_ns"].min() - start) / 1e9)
                    if valid.any() else np.nan
                )
                detail.append({
                    "method": method, "day": day_label, "seed": seed,
                    "k": "threshold", "delay_s": threshold_delay,
                    "positive_windows": int(
                        cur.loc[valid & cur.label.eq(1), "window_idx"].nunique()
                    ),
                })
                for k in TOPK:
                    first_end = None
                    positive_windows = 0
                    for _, group in cur.groupby("window_idx", sort=True):
                        top = group.nlargest(min(k, len(group)), "final_score")
                        if not top.label.eq(1).any():
                            continue
                        t_end_ns = int(group.window_end_ns.iloc[0])
                        if start <= t_end_ns <= end:
                            positive_windows += 1
                            if first_end is None or t_end_ns < first_end:
                                first_end = t_end_ns
                    detail.append({
                        "method": method, "day": day_label, "seed": seed,
                        "k": k,
                        "delay_s": (
                            (first_end - start) / 1e9
                            if first_end is not None else np.nan
                        ),
                        "positive_windows": positive_windows,
                    })
            for tag, label in (("graph", "Graph"),
                               ("flashrt_rep", "Complete state")):
                path = run_dir(root, day, seed, tag) / "predictions.parquet"
                if not path.exists():
                    continue
                frame = pd.read_parquet(
                    path, columns=["window_idx", "entity", "label",
                                   "base_score", "rcal"]
                )
                frame["entity"] = (
                    frame.entity.astype(str).str.strip().str.upper()
                )
                frame = manifest[manifest.day.eq(day_label)].drop(
                    columns="label"
                ).merge(
                    frame, on=["window_idx", "entity"],
                    how="left", validate="one_to_one",
                )
                if frame.label.isna().any():
                    raise ValueError(
                        f"missing {tag} keys for {day}/seed{seed}"
                    )
                base = frame.base_score.to_numpy(dtype=float)
                residual = frame.rcal.to_numpy(dtype=float)
                branch_scores = {
                    f"{label}+Forecast": mix_forecast(
                        base, residual, alpha=0.5
                    ),
                }
                for method, score in branch_scores.items():
                    cur = frame[["window_idx", "window_end_ns", "label"]].copy()
                    cur["final_score"] = score
                    for k in TOPK:
                        first_end = None
                        positive_windows = 0
                        for _, group in cur.groupby("window_idx", sort=True):
                            top = group.nlargest(min(k, len(group)),
                                                 "final_score")
                            if not top.label.eq(1).any():
                                continue
                            t_end_ns = int(group.window_end_ns.iloc[0])
                            if start <= t_end_ns <= end:
                                positive_windows += 1
                                if first_end is None or t_end_ns < first_end:
                                    first_end = t_end_ns
                        detail.append({
                            "method": method,
                            "day": day_label,
                            "seed": seed,
                            "k": k,
                            "delay_s": (
                                (first_end - start) / 1e9
                                if first_end is not None else np.nan
                            ),
                            "positive_windows": positive_windows,
                        })
    detail = pd.DataFrame(detail)
    summary = (
        detail.groupby(["method", "day", "k"], as_index=False, dropna=False)
        .agg(
            seeds=("seed", "nunique"),
            delay_s=("delay_s", "mean"),
            delay_sd=("delay_s", lambda x: x.std(ddof=1)),
            positive_windows=("positive_windows", "mean"),
        )
    )
    return detail, summary


def coverage_table(root: Path, manifest: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for day, day_label in DAYS:
        cur = manifest[manifest.day.eq(day_label)]
        rows.append({
            "day": day_label,
            "common_node_windows": len(cur),
            "common_windows": cur.window_idx.nunique(),
            "common_entities": cur.entity.nunique(),
            "positive_node_windows": int(cur.label.sum()),
            "positive_entities": cur.loc[cur.label.eq(1), "entity"].nunique(),
            "portent_key_coverage": 1.0,
            "graph_key_coverage": 1.0,
        })
    return pd.DataFrame(rows)


def write_markdown(root: Path, summary: pd.DataFrame,
                   eta: pd.DataFrame, topk: pd.DataFrame,
                   coverage: pd.DataFrame,
                   confusion: pd.DataFrame) -> None:
    out = root / "outputs/_baselines"
    if not summary.empty:
        lines = [
            "# Four-way branch ablation",
            "",
            "Forecast branches use the prespecified post-hoc mixture "
            "`0.5 * base + 0.5 * residual`; no branch was selected using "
            "attack labels.",
            "",
            "| Method | Day | Seeds | Node AUC | Node AP | Entity top-2 AUC | "
            "Entity top-2 AP | ADP | Top-100+ |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for _, r in summary.iterrows():
            lines.append(
                f"| {r.method} | {r.day[5:]} | {int(r.seeds)} | "
                f"{r.node_auc:.4f} ± {r.node_auc_sd:.4f} | "
                f"{r.node_ap:.4f} ± {r.node_ap_sd:.4f} | "
                f"{r.entity_top2_auc:.4f} ± {r.entity_top2_auc_sd:.4f} | "
                f"{r.entity_top2_ap:.4f} ± {r.entity_top2_ap_sd:.4f} | "
                f"{r.adp:.4f} ± {r.adp_sd:.4f} | "
                f"{r.top100_positive:.1f} |"
            )
        (out / "four_way_ablation.md").write_text(
            "\n".join(lines) + "\n", encoding="utf-8"
        )
        summary.to_csv(out / "four_way_ablation.csv", index=False)

    if not eta.empty:
        lines = [
            "# Common-key threshold sensitivity",
            "",
            "The benign target-FPR threshold is `1-eta` on the saved benign "
            "ECDF score. Counts are node-window TP/FP/FN on the 24,699-key "
            "common evaluation set.",
            "",
            "| Method | Day | eta | TP | FP | FN | P | R | F1 | MCC |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for _, r in eta.iterrows():
            lines.append(
                f"| {r.method} | {r.day[5:]} | {r.eta:.0e} | "
                f"{r.tp:.1f}±{r.tp_sd:.1f} | "
                f"{r.fp:.1f}±{r.fp_sd:.1f} | "
                f"{r.fn:.1f}±{r.fn_sd:.1f} | "
                f"{r.precision:.3f} | {r.recall:.3f} | "
                f"{r.f1:.3f} | {r.mcc:.3f} |"
            )
        (out / "threshold_sensitivity_common.md").write_text(
            "\n".join(lines) + "\n", encoding="utf-8"
        )
        eta.to_csv(out / "threshold_sensitivity_common.csv", index=False)

    if not topk.empty:
        lines = [
            "# Common-key Top-k delay",
            "",
            "Delay is the first in-stage window whose top-k candidates "
            "contain an annotated attack entity.",
            "",
            "| Method | Day | K | Delay (s) | Positive windows |",
            "|---|---:|---:|---:|---:|",
        ]
        for _, r in topk.sort_values(["day", "method", "k"]).iterrows():
            delay = "--" if pd.isna(r.delay_s) else f"{r.delay_s:.0f}"
            sd = "" if pd.isna(r.delay_sd) else f" ± {r.delay_sd:.0f}"
            lines.append(
                f"| {r.method} | {r.day[5:]} | {r.k} | {delay}{sd} | "
                f"{r.positive_windows:.1f} |"
            )
        (out / "topk_delay_common.md").write_text(
            "\n".join(lines) + "\n", encoding="utf-8"
        )
        topk.to_csv(out / "topk_delay_common.csv", index=False)

    if not confusion.empty:
        lines = [
            "# Common-key operating counts",
            "",
            "Node-window TP/FP/FN at each method's benign-calibrated "
            "`eta=1e-3` threshold on the 24,699-key common evaluation set. "
            "`Stage` counts seeds for which the day's single stage has an "
            "in-stage attack-entity alert.",
            "",
            "| Method | Day | Seeds | TP | FP | FN | P | R | F1 | MCC | Stage |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for _, r in confusion.iterrows():
            lines.append(
                f"| {r.method} | {r.day[5:]} | {int(r.seeds)} | "
                f"{r.tp:.1f}±{r.tp_sd:.1f} | "
                f"{r.fp:.1f}±{r.fp_sd:.1f} | "
                f"{r.fn:.1f}±{r.fn_sd:.1f} | "
                f"{r.precision:.3f} | {r.recall:.3f} | "
                f"{r.f1:.3f} | {r.mcc:.3f} | "
                f"{int(r.stage_detected)}/{int(r.seeds)} |"
            )
        (out / "confusion_common.md").write_text(
            "\n".join(lines) + "\n", encoding="utf-8"
        )
        confusion.to_csv(out / "confusion_common.csv", index=False)

    lines = [
        "# Common-key evaluation coverage",
        "",
        "| Day | Node-windows | Windows | Entities | Positive node-windows | "
        "Positive entities |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for _, r in coverage.iterrows():
        lines.append(
            f"| {r.day[5:]} | {int(r.common_node_windows):,} | "
            f"{int(r.common_windows):,} | {int(r.common_entities):,} | "
            f"{int(r.positive_node_windows):,} | "
            f"{int(r.positive_entities):,} |"
        )
    lines.extend([
        "",
        f"Aggregate: **{int(coverage.common_node_windows.sum()):,} "
        "node-windows**, **"
        f"{int(coverage.common_windows.sum()):,} window appearances**, **"
        f"{int(coverage.common_entities.sum()):,} entity-day units**, "
        f"**{int(coverage.positive_node_windows.sum()):,} positive "
        "node-windows**, and **"
        f"{int(coverage.positive_entities.sum()):,} positive entity-day "
        "units**.",
    ])
    (out / "common_key_coverage.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    coverage.to_csv(out / "common_key_coverage.csv", index=False)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    args = ap.parse_args()
    root = Path(args.root)
    manifest = load_manifest(root)
    detail, summary = four_way(root)
    eta_detail, eta_summary = eta_tables(root, manifest)
    confusion_detail, confusion_summary = confusion_table(root, manifest)
    stages = json.loads(
        (root / "data/processed/cadets_e3/attack_stages.json").read_text(
            encoding="utf-8"
        )
    )
    topk_detail, topk_summary = topk_tables(root, manifest, stages)
    coverage = coverage_table(root, manifest)
    out = root / "outputs/_baselines"
    out.mkdir(parents=True, exist_ok=True)
    if not detail.empty:
        detail.to_csv(out / "four_way_ablation_detail.csv", index=False)
    eta_detail.to_csv(out / "threshold_sensitivity_common_detail.csv",
                      index=False)
    topk_detail.to_csv(out / "topk_delay_common_detail.csv", index=False)
    confusion_detail.to_csv(out / "confusion_common_detail.csv", index=False)
    write_markdown(
        root, summary, eta_summary, topk_summary, coverage, confusion_summary
    )
    print(f"[ok] four-way rows: {len(summary)}")
    print(f"[ok] eta rows: {len(eta_summary)}")
    print(f"[ok] top-k rows: {len(topk_summary)}")
    print(f"[ok] confusion rows: {len(confusion_summary)}")
    print(f"[ok] common keys: {len(manifest):,}")


if __name__ == "__main__":
    main()
