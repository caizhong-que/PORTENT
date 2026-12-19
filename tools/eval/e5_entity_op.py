"""Entity-level operating points (eta=1e-3) for the E5 smoke runs (a=0.5)."""
import json

import pandas as pd


RUNS = {
    "CADETS_0516": "outputs/_smoke_cadets_e5_0516/cadets_e5_seed17_flashrt_rep",
    "CADETS_0517": "outputs/_smoke_cadets_e5/cadets_e5_seed17_flashrt_rep",
    "THEIA": "outputs/_smoke_theia_e5/theia_e5_seed17_flashrt_rep",
    "CLEARSCOPE": "outputs/_smoke_clearscope_e5/clearscope_e5_seed17_flashrt_rep",
}


def main() -> None:
    pooled = {"CADETS": [0, 0, 0, 0], "THEIA": [0, 0, 0, 0],
              "CLEARSCOPE": [0, 0, 0, 0]}
    for name, d in RUNS.items():
        df = pd.read_parquet(f"{d}/predictions.parquet")
        m = json.load(open(f"{d}/metrics.json"))
        theta = m["threshold"]
        g = df.groupby("entity").agg(
            score=("final_score", "max"), label=("label", "max")
        )
        y = g["label"].to_numpy(dtype=int)
        s = g["score"].to_numpy(dtype=float)
        pred = s >= theta
        tp = int((pred & y.astype(bool)).sum())
        fp = int((pred & ~y.astype(bool)).sum())
        fn = int((~pred & y.astype(bool)).sum())
        tn = int((~pred & ~y.astype(bool)).sum())
        ds = "CADETS" if name.startswith("CADETS") else name
        pooled[ds][0] += tp
        pooled[ds][1] += fp
        pooled[ds][2] += fn
        pooled[ds][3] += tn
        print(f"{name}: entity TP={tp} FP={fp} FN={fn} TN={tn} "
              f"n+={int(y.sum()):,}")
    print("\npooled:")
    for ds, (tp, fp, fn, tn) in pooled.items():
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * p * r / (p + r) if p + r else 0.0
        print(f"  {ds}: TP={tp} FP={fp} P={p:.3f} R={r:.3f} F1={f1:.3f}")


if __name__ == "__main__":
    main()
