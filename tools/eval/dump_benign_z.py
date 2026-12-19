"""Dump benign per-component calibrated states for label-free weight search.

Loads a saved checkpoint and re-scores the benign calibration splits
(comp_cal + score_cal) with the frozen models, saving the calibrated
component vector z and availability mask b per node-window. This gives
the aligned joint component distribution on benign data, which the
per-component calibrators alone cannot provide (sorting destroys
alignment).

Usage:
  python tools/eval/dump_benign_z.py --config configs/cadets_attack12_15s.yaml
      --checkpoint outputs/cadets_attack12_15s_full/cadets_seed17_flashrt_rep/checkpoints/checkpoint.pt
      --out outputs/cadets/benign_z_4d12.parquet
"""
from __future__ import annotations

import argparse
import sys

sys.path.insert(0, ".")

import pandas as pd

import run  # noqa: E402  (project root module)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/cadets_attack12_15s.yaml")
    ap.add_argument(
        "--checkpoint", default=(
            "outputs/cadets_attack12_15s_full/cadets_seed17_flashrt_rep/"
            "checkpoints/checkpoint.pt"))
    ap.add_argument("--out", default="outputs/cadets/benign_z_4d12.parquet")
    ap.add_argument("--limit-benign", type=int, default=1200)
    ap.add_argument("--max-batch-events", type=int, default=100000)
    args = ap.parse_args()

    cfg = run.load_config(args.config)
    cfg["data"]["limit_benign_windows"] = args.limit_benign
    cfg["train"]["max_batch_events"] = args.max_batch_events
    device = run.get_device(cfg["train"]["device"])

    payload = run._load_state(args.checkpoint)
    (vocab, models, _forecaster, calibrators, _residual_scorer,
     _residual_cal, _final_cal, _theta) = run.restore_checkpoint(
        cfg, payload, device)

    benign_windows, _ = run.materialize_windows(cfg, benign_only=True)
    parts = run.chronological_split(benign_windows, cfg["data"]["splits"])
    components = run.variant_components("flashrt_rep")

    rows = []
    for split in ("comp_cal", "score_cal"):
        for win in parts[split]:
            res = run.score_window_states(
                cfg, vocab, models["seq"], models["graph"], win,
                calibrators, device, components=components)
            for _v, (_raw, st) in res.items():
                if st is not None:
                    rows.append({
                        "window_idx": win.idx,
                        "host": st.key[1],
                        "entity": st.key[2],
                        "split": split,
                        "z": st.z.tolist(),
                        "b": st.b.tolist(),
                    })
    df = pd.DataFrame(rows)
    df.to_parquet(args.out)
    print(f"[dump] {len(df)} node-windows ({df['split'].value_counts().to_dict()}) "
          f"-> {args.out}")


if __name__ == "__main__":
    main()
