"""Merge the three per-day CADETS evaluations into one comparison table.

Inputs (produced by the per-day pipeline):
  outputs/cadets_attack{06,12,13}_15s_full/reconstruct_enhanced_{06,12,13}.json
  outputs/cadets_attack{06,12,13}_15s_full/orthrus_alignment_{06,12,13}.json

Outputs:
  - merged reconstruction confusion matrices at each consistent top-K
    (TP/FP/TN/FN/P/R/F1/MCC), plus the "per-day best-K" merged point;
  - merged ORTHRUS-aligned node-level theta operating point;
  - ORTHRUS official numbers for reference (CADETS_E3 full / ano).

Caveats printed explicitly:
  * per-day GT rows sum to 75, but the union is 72 unique nodes (three
    nodes appear in both the Apr-12 and Apr-13 ground truths);
  * ORTHRUS TN (268,075) covers 4 full days and is not comparable to our
    test-window node pools;
  * ORTHRUS's own window size is 15 minutes; ours is 15 seconds.

Usage:
  python tools/eval/merge_days.py [--out outputs/cadets/merged_days.json]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import auc, precision_recall_curve, roc_curve


DAYS = ["06", "12", "13"]
RANK_KS = [5, 10, 15, 20, 50, 100, 200]

ORTHRUS_REF = {
    "full": {"tp": 22, "fp": 10, "tn": 268075, "fn": 46,
             "precision": 0.69, "recall": 0.32, "mcc": 0.47},
    "ano": {"tp": 15, "fp": 0, "tn": 268085, "fn": 53,
            "precision": 1.00, "recall": 0.22, "mcc": 0.47},
}


def mcc(tp, fp, tn, fn):
    den = ((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)) ** 0.5
    return (tp * tn - fp * fn) / den if den else 0.0


def summarize(tp, fp, tn, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return {"tp": tp, "fp": fp, "tn": tn, "fn": fn,
            "precision": round(p, 4), "recall": round(r, 4),
            "f1": round(f1, 4), "mcc": round(mcc(tp, fp, tn, fn), 4)}


def load(path):
    return json.load(open(path, encoding="utf-8"))


def node_level_roc_pr(pred_path):
    """Node-level aggregation (ORTHRUS style): per-entity max score and
    max label over the day's test span."""
    df = pd.read_parquet(pred_path)
    g = df.groupby("entity").agg(score=("final_score", "max"),
                                 label=("label", "max"))
    y = g["label"].to_numpy(dtype=float)
    s = g["score"].to_numpy(dtype=float)
    if y.sum() == 0 or y.sum() == len(y):
        return None, None, None
    fpr, tpr, _ = roc_curve(y, s)
    prec, rec, _ = precision_recall_curve(y, s)
    return {"auroc": float(auc(fpr, tpr)),
            "auprc": float(auc(rec, prec)),
            "n": int(len(y)),
            "n_positive": int(y.sum())}, \
        {"fpr": fpr.tolist(), "tpr": tpr.tolist()}, \
        {"precision": prec.tolist(), "recall": rec.tolist()}


def plot_roc_pr(roc_curves, pr_curves, out_png, per_day_roc):
    """ROC (left) and PR (right) curves: per-day + pooled."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[plot] matplotlib not available; skipping PNG")
        return False

    colors = {"06": "#1f77b4", "12": "#ff7f0e", "13": "#2ca02c"}
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    ax = axes[0]
    for key, curve in roc_curves.items():
        day = key.split("_")[-1]
        if day == "pooled":
            ax.plot(curve["fpr"], curve["tpr"], "k--", lw=2,
                    label=f"pooled (AUROC={auc(curve['fpr'], curve['tpr']):.3f})")
        else:
            auroc = per_day_roc.get(day, {}).get("auroc")
            lab = f"day {day} (AUROC={auroc:.3f})" if auroc else f"day {day}"
            ax.plot(curve["fpr"], curve["tpr"], color=colors.get(day, "gray"),
                    lw=1.5, label=lab)
    ax.plot([0, 1], [0, 1], ":", color="gray", lw=1)
    ax.set_xlabel("FPR"); ax.set_ylabel("TPR")
    ax.set_title("ROC (node-level)"); ax.legend(fontsize=8); ax.grid(alpha=0.3)

    ax = axes[1]
    for key, curve in pr_curves.items():
        day = key.split("_")[-1]
        if day == "pooled":
            ax.plot(curve["recall"], curve["precision"], "k--", lw=2,
                    label=f"pooled (AUPRC={auc(curve['recall'], curve['precision']):.3f})")
        else:
            auprc = per_day_roc.get(day, {}).get("auprc")
            lab = f"day {day} (AUPRC={auprc:.3f})" if auprc else f"day {day}"
            ax.plot(curve["recall"], curve["precision"],
                    color=colors.get(day, "gray"), lw=1.5, label=lab)
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
    ax.set_title("PR (node-level)"); ax.legend(fontsize=8); ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    print(f"[plot] saved {out_png}")
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/cadets/merged_days.json")
    ap.add_argument("--plot", nargs="?", const="outputs/cadets/roc_pr.png",
                    default=None,
                    help="also save ROC/PR curves PNG (optional path)")
    args = ap.parse_args()

    recon, align, gt = {}, {}, {}
    for d in DAYS:
        rp = Path(f"outputs/cadets_attack{d}_15s_full/reconstruct_enhanced_{d}.json")
        ap_ = Path(f"outputs/cadets_attack{d}_15s_full/orthrus_alignment_{d}.json")
        if rp.exists():
            recon[d] = load(rp)
            gt[d] = recon[d]["gt_total"]
        else:
            print(f"[warn] missing reconstruction: {rp}")
        if ap_.exists():
            align[d] = load(ap_)
    if not recon:
        raise SystemExit("no per-day results found; run the per-day pipeline first")

    gt_sum = sum(gt.values())
    print(f"\nGT per day: {gt}  (sum {gt_sum}; unique union 72)")

    print("\n== Merged reconstruction, consistent top-K (TP/FP/TN/FN summed per day) ==")
    print(f"{'topK':>6s} {'TP':>3s} {'FP':>5s} {'TN':>7s} {'FN':>3s} "
          f"{'P':>6s} {'R':>6s} {'F1':>6s} {'MCC':>7s}")
    merged_ops = {}
    for k in RANK_KS:
        key = f"top{k}"
        if not all(key in recon[d]["operating_points"] for d in recon):
            continue
        tp = sum(recon[d]["operating_points"][key]["tp"] for d in recon)
        fp = sum(recon[d]["operating_points"][key]["fp"] for d in recon)
        fn = sum(recon[d]["operating_points"][key]["fn"] for d in recon)
        tn = sum(recon[d]["operating_points"][key]["tn"] for d in recon)
        s = summarize(tp, fp, tn, fn)
        merged_ops[key] = s
        print(f"{key:>6s} {s['tp']:>3d} {s['fp']:>5d} {s['tn']:>7d} {s['fn']:>3d} "
              f"{s['precision']:>6.3f} {s['recall']:>6.3f} {s['f1']:>6.3f} {s['mcc']:>7.4f}")

    # Per-day best-K (highest F1) then merged.
    best = {}
    for d, r in recon.items():
        ops = r["operating_points"]
        b = max(ops, key=lambda k: ops[k]["f1"])
        best[d] = (b, ops[b])
    print("\n== Per-day best-K (by F1) ==")
    tp = fp = tn = fn = 0
    for d, (k, v) in best.items():
        tp += v["tp"]; fp += v["fp"]; tn += v["tn"]; fn += v["fn"]
        print(f"  day {d}: {k} TP={v['tp']} FP={v['fp']} P={v['precision']:.3f} "
              f"R={v['recall']:.3f} F1={v['f1']:.3f}")
    s = summarize(tp, fp, tn, fn)
    print(f"  merged: TP={s['tp']} FP={s['fp']} TN={s['tn']} FN={s['fn']} "
          f"P={s['precision']:.3f} R={s['recall']:.3f} F1={s['f1']:.3f} MCC={s['mcc']:.3f}")

    if align:
        print("\n== Merged ORTHRUS-aligned node-level theta ==")
        tp = fp = tn = fn = 0
        for d, a in align.items():
            th = a["node_max_agg"]["threshold_theta"]
            tp += th["tp"]; fp += th["fp"]; tn += th["tn"]; fn += th["fn"]
        s = summarize(tp, fp, tn, fn)
        print(f"  TP={s['tp']} FP={s['fp']} TN={s['tn']} FN={s['fn']} "
              f"P={s['precision']:.3f} R={s['recall']:.3f} F1={s['f1']:.3f} MCC={s['mcc']:.3f}")

    # Service-parent EXECUTE gate (attack-type-specific operating point).
    # Uses the low-frequency variant by default (recommended P@top10=0.70).
    print("\n== Service-parent EXECUTE gate (low-frequency) ==")
    gate = {}
    for d in DAYS:
        gp = Path(f"outputs/cadets_attack{d}_15s_full/"
                  f"service_exec_gate_{d}_lowfreq.json")
        if not gp.exists():
            gp = Path(f"outputs/cadets_attack{d}_15s_full/"
                      f"service_exec_gate_{d}.json")
        if gp.exists():
            gate[d] = load(gp)
    gate_merged = {}
    for d, gd in gate.items():
        print(f"  day {d}: candidates={gd['n_candidates']} "
              f"GT={gd['n_gt_in_candidates']} max_exec={gd['max_exec']}")
        for k, v in gd["operating_points"].items():
            fp = v["alerts"] - v["tp"]
            print(f"    {k}: TP={v['tp']} FP={fp} P={v['precision']:.2f}")
        gate_merged[d] = gd["operating_points"]
    if gate:
        for k in ["top5", "top10", "top20"]:
            if all(k in gate[d]["operating_points"] for d in gate):
                tp = sum(gate[d]["operating_points"][k]["tp"] for d in gate)
                alerts = sum(gate[d]["operating_points"][k]["alerts"] for d in gate)
                gate_merged[f"merged_{k}"] = {
                    "tp": tp, "fp": alerts - tp, "alerts": alerts,
                    "precision": round(tp / max(1, alerts), 3),
                }
                print(f"  merged {k}: TP={tp} FP={alerts - tp} "
                      f"P={tp / max(1, alerts):.3f} (alerts={alerts})")

    # ROC / PR: per-day node-level, then pooled across days.
    print("\n== ROC / PR (node-level) ==")
    per_day_roc = {}
    roc_curves, pr_curves = {}, {}
    for d in DAYS:
        pp = Path(f"outputs/cadets_attack{d}_15s_full/"
                  f"cadets_seed17_flashrt_rep/predictions.parquet")
        if not pp.exists():
            print(f"  [warn] missing predictions: {pp}")
            continue
        res, roc, pr = node_level_roc_pr(pp)
        if res is None:
            print(f"  day {d}: no positive labels -> ROC/PR undefined")
            continue
        per_day_roc[d] = res
        roc_curves[f"roc_{d}"] = roc
        pr_curves[f"pr_{d}"] = pr
        print(f"  day {d}: AUROC={res['auroc']:.4f} AUPRC={res['auprc']:.4f} "
              f"n={res['n']} n+={res['n_positive']}")

    # Rebuild pooled labels/scores cleanly (per-day loop above kept both).
    pooled_y, pooled_s = [], []
    for d in DAYS:
        pp = Path(f"outputs/cadets_attack{d}_15s_full/"
                  f"cadets_seed17_flashrt_rep/predictions.parquet")
        if not pp.exists():
            continue
        df = pd.read_parquet(pp)
        g = df.groupby("entity").agg(score=("final_score", "max"),
                                     label=("label", "max"))
        pooled_y.extend(g["label"].astype(int).tolist())
        pooled_s.extend(g["score"].tolist())
    y_all = np.asarray(pooled_y, dtype=float)
    s_all = np.asarray(pooled_s, dtype=float)
    if y_all.sum() > 0 and y_all.sum() < len(y_all):
        fpr, tpr, _ = roc_curve(y_all, s_all)
        prec, rec, _ = precision_recall_curve(y_all, s_all)
        print(f"  POOLED: AUROC={auc(fpr, tpr):.4f} AUPRC={auc(rec, prec):.4f} "
              f"n={len(y_all)} n+={int(y_all.sum())}")
        roc_curves["roc_pooled"] = {"fpr": fpr.tolist(), "tpr": tpr.tolist()}
        pr_curves["pr_pooled"] = {"precision": prec.tolist(),
                                  "recall": rec.tolist()}
    else:
        print("  POOLED: no positive labels -> ROC/PR undefined")

    if args.plot:
        plot_roc_pr(roc_curves, pr_curves, args.plot, per_day_roc)

    print("\n== ORTHRUS official reference (CADETS_E3) ==")
    for name, r in ORTHRUS_REF.items():
        print(f"  {name:>4s}: TP={r['tp']} FP={r['fp']} TN={r['tn']} FN={r['fn']} "
              f"P={r['precision']:.2f} R={r['recall']:.2f} MCC={r['mcc']:.2f}")
    print("\nNOTE: ORTHRUS TN covers 4 full days; our TN covers test-window node pools.")
    print("NOTE: ORTHRUS uses 15-min windows; we use 15-s windows.")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "gt_per_day": gt, "gt_sum": gt_sum, "gt_unique": 72,
        "reconstruction_merged": merged_ops,
        "reconstruction_per_day_best": {d: {"op": k, **v}
                                        for d, (k, v) in best.items()},
        "service_exec_gate": gate_merged,
        "roc_pr_per_day": per_day_roc,
        "roc_curves": roc_curves,
        "pr_curves": pr_curves,
        "orthrus_reference": ORTHRUS_REF,
    }, indent=2), encoding="utf-8")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
