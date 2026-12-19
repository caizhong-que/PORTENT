#!/usr/bin/env python3
"""Extract attack time windows from the DARPA TC E3 ground-truth PDF."""
from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import pytz

import pdfplumber


NANOS = 1_000_000_000


@dataclass(frozen=True)
class AttackWindow:
    dataset: str
    attack_id: str
    start_ns: int
    end_ns: int
    description: str


def dt_to_ns(value: datetime) -> int:
    return int(value.timestamp() * NANOS)


def parse_pdf_windows(pdf_path: str) -> list[AttackWindow]:
    pages: list[str] = []

    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            pages.append(page.extract_text() or "")

    text = "\n".join(pages)

    pattern = re.compile(
        r"(?:^|\n)\s*(2018-\d{2}-\d{2})\s+(\d{4})\s+"
        r"(CADETS|THEIA|TRACE|FiveDirections|FAROS|ClearScope|TA5\.2)\s+",
        re.IGNORECASE,
    )

    windows: list[AttackWindow] = []
    seen: set[tuple[str, str, str]] = set()

    for match in pattern.finditer(text):
        date_raw, hhmm, platform_raw = match.groups()
        platform = platform_raw.upper().replace("TA5.2", "TA5_2")
        key = (date_raw, hhmm, platform)

        if key in seen:
            continue

        seen.add(key)
        # DARPA TC E3 report times are US/Eastern (EDT in April). The audit
        # stream timestamps are UTC, so localize then convert (ORTHRUS does
        # the same with pytz US/Eastern). Treating them as UTC shifts every
        # stage 4 hours early (verified against ORTHRUS GT event timestamps:
        # attack 06 at 15:22-16:08 UTC, attack 12 at 17:59-18:39 UTC,
        # attack 13 at 13:03-13:16 UTC).
        naive = datetime(
            int(date_raw[:4]),
            int(date_raw[5:7]),
            int(date_raw[8:10]),
            int(hhmm[:2]),
            int(hhmm[2:4]),
        )
        start_dt = pytz.timezone("US/Eastern").localize(naive)

        windows.append(
            AttackWindow(
                dataset=platform,
                attack_id=f"pdf_{platform}_{date_raw}_{hhmm}",
                start_ns=dt_to_ns(start_dt - timedelta(minutes=45)),
                end_ns=dt_to_ns(start_dt + timedelta(hours=2)),
                description=match.group(0).strip(),
            )
        )

    return windows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pdf", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    windows = parse_pdf_windows(args.pdf)
    selected = [
        {
            "id": window.attack_id,
            "dataset": window.dataset,
            "start_ns": window.start_ns,
            "end_ns": window.end_ns,
            "description": window.description,
        }
        for window in windows
        if window.dataset == args.dataset.upper()
    ]

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(selected, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(
        f"[ok] {args.dataset}: {len(selected)} attack stages -> {output}"
    )


if __name__ == "__main__":
    main()
