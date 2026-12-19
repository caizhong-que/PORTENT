"""Recompute top-100 delays with the earliest in-span stage anchor."""
import gzip
import json

import pandas as pd


RUNS = {
    "CADETS 4/6": ("outputs/cadets_attack06_15s_full/cadets_seed17_flashrt_rep",
                   "data/processed/cadets_e3/cadets_attack06_15s.csv.gz",
                   "data/processed/cadets_e3/attack_stages.json",
                   "outputs/cadets_attack06_15s_full/cadets_seed17_flashrt_rep/metrics.json"),
    "CADETS 4/12": ("outputs/cadets_attack12_15s_full/cadets_seed17_flashrt_rep",
                    "data/processed/cadets_e3/cadets_attack12_15s.csv.gz",
                    "data/processed/cadets_e3/attack_stages.json",
                    "outputs/cadets_attack12_15s_full/cadets_seed17_flashrt_rep/metrics.json"),
    "CADETS 4/13": ("outputs/cadets_attack13_15s_full/cadets_seed17_flashrt_rep",
                    "data/processed/cadets_e3/cadets_attack13_15s.csv.gz",
                    "data/processed/cadets_e3/attack_stages.json",
                    "outputs/cadets_attack13_15s_full/cadets_seed17_flashrt_rep/metrics.json"),
    "THEIA Firefox": ("outputs/theia_firefox_15s/theia_seed17_flashrt_rep",
                      "data/processed/theia_e3/theia_firefox_test.csv.gz",
                      "data/processed/cadets_e3/theia_attack_stages.json",
                      "outputs/theia_firefox_15s/theia_seed17_flashrt_rep/metrics.json"),
    "THEIA Browser": ("outputs/theia_browser_15s/theia_seed17_flashrt_rep",
                      "data/processed/theia_e3/theia_browser_test.csv.gz",
                      "data/processed/cadets_e3/theia_attack_stages.json",
                      "outputs/theia_browser_15s/theia_seed17_flashrt_rep/metrics.json"),
    "CLEARSCOPE": ("outputs/clearscope_e3/clearscope_seed17_flashrt_rep",
                   "data/processed/clearscope_e3/clearscope_test_attack.csv.gz",
                   "data/processed/clearscope_e3/clearscope_attack_stages.json",
                   "outputs/clearscope_e3/clearscope_seed17_flashrt_rep/metrics.json"),
}


def first_ts(csv_path: str) -> float:
    with gzip.open(csv_path, "rt", encoding="utf-8", errors="replace",
                   newline="") as fh:
        for line in fh:
            if line.startswith("actorID"):
                continue
            return int(line.split(",")[5]) / 1e9
    return 0.0


def main() -> None:
    delays = []
    for name, (d, csv_path, stages_path, mpath) in RUNS.items():
        df = pd.read_parquet(f"{d}/predictions.parquet")
        m = json.load(open(mpath))
        t_first = first_ts(csv_path)
        w0 = int(df["window_idx"].min())
        w1 = int(df["window_idx"].max())
        t_lo = t_first + w0 * 15.0
        t_hi = t_first + (w1 + 1) * 15.0
        stages = json.load(open(stages_path))
        in_span = [s for s in stages
                   if int(s["end_ns"]) / 1e9 >= t_lo and
                   int(s["start_ns"]) / 1e9 <= t_hi]
        anchor = min(int(s["start_ns"]) / 1e9 for s in in_span)
        best = None
        for w, grp in df.groupby("window_idx"):
            top = grp.nlargest(100, "final_score")
            if top["label"].max() >= 1:
                wt = t_first + float(w) * 15.0
                delay = wt - anchor
                if best is None or delay < best:
                    best = delay
        delays.append(best)
        print(f"{name}: test span {w0}-{w1} -> {t_lo:.0f}-{t_hi:.0f} "
              f"anchor={anchor:.0f} in-span={[s['id'] for s in in_span][:3]} "
              f"top100={best:.0f}")
    import statistics as st
    finite = [d for d in delays if d is not None]
    print("median top-100 delay =", round(st.median(finite), 1),
          "s =", round(st.median(finite) / 60, 1), "min")


if __name__ == "__main__":
    main()
