"""Per-seed threshold and top-100 delays for the delay table."""
import gzip
import json
import statistics as st

import pandas as pd


RUNS = {
    "CADETS 4/6": ("outputs/cadets_attack06_15s_full/cadets_seed%s_flashrt_rep",
                   "data/processed/cadets_e3/cadets_attack06_15s.csv.gz",
                   "data/processed/cadets_e3/attack_stages.json", "pdf_CADETS_2018-04-06_1100"),
    "CADETS 4/12": ("outputs/cadets_attack12_15s_full/cadets_seed%s_flashrt_rep",
                    "data/processed/cadets_e3/cadets_attack12_15s.csv.gz",
                    "data/processed/cadets_e3/attack_stages.json", "pdf_CADETS_2018-04-12_1400"),
    "CADETS 4/13": ("outputs/cadets_attack13_15s_full/cadets_seed%s_flashrt_rep",
                    "data/processed/cadets_e3/cadets_attack13_15s.csv.gz",
                    "data/processed/cadets_e3/attack_stages.json", "pdf_CADETS_2018-04-13_0900"),
    "THEIA Firefox": ("outputs/theia_firefox_15s/theia_seed%s_flashrt_rep",
                      "data/processed/theia_e3/theia_firefox_test.csv.gz",
                      "data/processed/cadets_e3/theia_attack_stages.json",
                      "pdf_THEIA_2018-04-10_1400"),
    "THEIA Browser": ("outputs/theia_browser_15s/theia_seed%s_flashrt_rep",
                      "data/processed/theia_e3/theia_browser_test.csv.gz",
                      "data/processed/cadets_e3/theia_attack_stages.json",
                      "pdf_THEIA_2018-04-12_1200"),
    "CLEARSCOPE": ("outputs/clearscope_e3/clearscope_seed%s_flashrt_rep",
                   "data/processed/clearscope_e3/clearscope_test_attack.csv.gz",
                   "data/processed/clearscope_e3/clearscope_attack_stages.json",
                   "pdf_CLEARSCOPE_2018-04-11_1354"),
}


def first_ts(csv_path: str) -> float:
    with gzip.open(csv_path, "rt", encoding="utf-8", errors="replace",
                   newline="") as fh:
        for line in fh:
            if line.startswith("actorID"):
                continue
            return int(line.split(",")[5]) / 1e9
    return 0.0


def stage_start(stages_path: str, stage_id: str) -> float:
    stages = json.load(open(stages_path))
    for s in stages:
        if s["id"] == stage_id:
            return int(s["start_ns"]) / 1e9
    raise KeyError(stage_id)


def main() -> None:
    for name, (tmpl, csv_path, stages_path, sid) in RUNS.items():
        t_first = first_ts(csv_path)
        s_start = stage_start(stages_path, sid)
        print(f"== {name} ==")
        for s in ["17", "29", "41"]:
            d = tmpl % s
            df = pd.read_parquet(f"{d}/predictions.parquet")
            best = None
            for w, grp in df.groupby("window_idx"):
                top = grp.nlargest(100, "final_score")
                if top["label"].max() >= 1:
                    wtime = t_first + float(w) * 15.0
                    delay = wtime - s_start
                    if best is None or delay < best:
                        best = delay
            m = json.load(open(f"{d}/metrics.json"))
            th = m.get("delay", {}).get("median_delay")
            th_s = f"{th:.0f}" if th and th == th else "--"
            b_s = f"{best:.0f}" if best is not None else "--"
            print(f"  seed {s}: threshold_delay={th_s} top100_delay={b_s}")


if __name__ == "__main__":
    main()
