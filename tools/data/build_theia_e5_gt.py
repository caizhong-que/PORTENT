"""Build THEIA E5 labels and attack stages from the ORTHRUS GT file.

The ORTHRUS protocol (baselines/orthrus/src/config.py, THEIA_E5) uses
test days May 14-15 with the single attack window 2019-05-15 14:47--15:08
UTC (node_THEIA_1_Firefox_Drakon_APT_BinFmt_Elevate_Inject.csv).
"""
from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path


NANOS = 1_000_000_000


def dt_to_ns(value: datetime) -> int:
    return int(value.replace(tzinfo=timezone.utc).timestamp() * NANOS)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", default=(
        "baselines/orthrus/Ground_Truth/darpa/darpa/E5-THEIA/"
        "node_THEIA_1_Firefox_Drakon_APT_BinFmt_Elevate_Inject.csv"))
    ap.add_argument("--outdir", default="data/processed/theia_e5")
    args = ap.parse_args()

    nodes: list[str] = []
    with open(args.gt, encoding="utf-8") as fh:
        for row in csv.reader(fh):
            if row and str(row[0]).strip():
                nodes.append(str(row[0]).strip().upper())
    nodes = sorted(set(nodes))

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "theia_e5_labels.json").write_text(
        json.dumps(nodes, indent=1), encoding="utf-8")

    stage = {
        "id": "pdf_THEIA_2019-05-15_1447",
        "dataset": "THEIA_E5",
        "start_ns": dt_to_ns(datetime(2019, 5, 15, 14, 47)),
        "end_ns": dt_to_ns(datetime(2019, 5, 15, 15, 8)),
        "description": "2019-05-15 1447 E5 THEIA",
    }
    (outdir / "theia_e5_attack_stages.json").write_text(
        json.dumps([stage], indent=1), encoding="utf-8")

    print(f"[theia-e5-gt] {len(nodes)} nodes; stage "
          f"{stage['start_ns']}..{stage['end_ns']}")


if __name__ == "__main__":
    main()
