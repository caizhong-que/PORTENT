"""Extract named members of a CADETS tar.gz archive and report their span.

The day-11..13 shards only exist inside `ta1-cadets-e3-official-1.json.tar.gz`
(19 GB extracted). Extracting just the members needed for a given date range
avoids materialising the whole archive on a 27 GB free disk.

Usage:
    python tools/data/extract_shards.py --archive <tar.gz> --members .json.3 .json.4
"""
from __future__ import annotations

import argparse
import datetime
import json
import tarfile
import time
from pathlib import Path

KEY = "com.bbn.tc.schema.avro.cdm18.Event"


def _span(path: Path) -> tuple[int, int, int]:
    """First/last event timestamp and the event count of an extracted shard."""
    first = last = None
    n = 0
    with path.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if KEY not in line:
                continue
            i = line.find('"timestampNanos":')
            if i < 0:
                continue
            j = line.find(",", i + 17)
            try:
                ts = int(line[i + 17:j].strip())
            except ValueError:
                continue
            n += 1
            if first is None:
                first = ts
            last = ts
    return first or 0, last or 0, n


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--archive", required=True)
    ap.add_argument("--members", nargs="+", required=True,
                    help="member name suffixes after the archive stem, "
                         "e.g. for ta1-cadets-e3-official-1.json.tar.gz the "
                         "members are '.3', '.4'")
    ap.add_argument("--outdir", default="")
    args = ap.parse_args()

    archive = Path(args.archive)
    outdir = Path(args.outdir) if args.outdir else archive.parent
    outdir.mkdir(parents=True, exist_ok=True)
    stem = archive.name.replace(".tar.gz", "")
    print(f"[archive] {archive} stem={stem} wanted={args.members}",
          flush=True)

    with tarfile.open(archive, "r:gz") as tar:
        seen: list[str] = []
        wanted = {}
        for suffix in args.members:
            # Accept either a suffix after the archive stem (".3") or the full
            # member name ("ta1-cadets-e3-official-2.json"), because the first
            # member of an archive has an empty suffix.
            name = suffix if suffix.startswith(stem) else stem + suffix
            wanted[name] = str(outdir / name)
        extracted = set()
        for member in tar:
            seen.append(member.name)
            target = wanted.get(member.name)
            if target is None:
                continue
            extracted.add(member.name)
            t0 = time.perf_counter()
            src = tar.extractfile(member)
            with open(target, "wb") as out:
                while True:
                    chunk = src.read(1 << 22)
                    if not chunk:
                        break
                    out.write(chunk)
            print(f"[extract] {member.name} -> {member.size / 1e9:.2f} GB in "
                  f"{time.perf_counter() - t0:.0f}s", flush=True)
            first, last, n = _span(Path(target))
            if first:
                print(f"[span] {member.name}: {n:,} events "
                      f"{datetime.datetime.utcfromtimestamp(first / 1e9)} -> "
                      f"{datetime.datetime.utcfromtimestamp(last / 1e9)}",
                      flush=True)
            print(json.dumps({"member": member.name, "first_ns": first,
                              "last_ns": last, "events": n}), flush=True)
        missing = sorted(set(wanted) - extracted)
        if missing:
            print(f"[error] archive members not found: {missing}", flush=True)
            print(f"[error] archive contains: {seen}", flush=True)
            return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
