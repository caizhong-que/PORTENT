"""Download a public Google Drive file with parallel HTTP range requests."""
from __future__ import annotations

import argparse
import html
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests


def resolve_download(file_id: str) -> tuple[str, dict[str, str], int]:
    session = requests.Session()
    response = session.get(
        f"https://drive.google.com/uc?id={file_id}", timeout=60
    )
    response.raise_for_status()
    form = re.search(
        r'<form[^>]+action="([^"]+)"[^>]*>(.*?)</form>',
        response.text,
        re.S,
    )
    if not form:
        raise RuntimeError("Google Drive confirmation form not found")
    action = html.unescape(form.group(1))
    params = {
        key: html.unescape(value)
        for key, value in re.findall(
            r'<input[^>]+name="([^"]+)"[^>]+value="([^"]*)"',
            form.group(2),
        )
    }
    probe = session.get(
        action,
        params=params,
        headers={"Range": "bytes=0-0"},
        stream=True,
        timeout=60,
    )
    probe.raise_for_status()
    content_range = probe.headers.get("Content-Range", "")
    match = re.search(r"/([0-9]+)$", content_range)
    if not match:
        raise RuntimeError(f"missing content range: {content_range!r}")
    total = int(match.group(1))
    probe.close()
    return action, params, total


def download_chunk(
    file_id: str,
    start: int,
    end: int,
    target: Path,
) -> Path:
    expected = end - start + 1
    if target.exists() and target.stat().st_size == expected:
        return target
    temporary = target.with_suffix(target.suffix + ".tmp")
    for attempt in range(1, 6):
        try:
            # Google Drive issues a connection-scoped confirmation token.
            # Resolve one per range instead of sharing it across workers.
            action, params, _ = resolve_download(file_id)
            with requests.get(
                action,
                params=params,
                headers={"Range": f"bytes={start}-{end}"},
                stream=True,
                timeout=(60, 180),
            ) as response:
                response.raise_for_status()
                written = 0
                with temporary.open("wb") as handle:
                    for block in response.iter_content(1024 * 1024):
                        if block:
                            handle.write(block)
                            written += len(block)
            if written != expected:
                raise IOError(f"chunk size {written} != {expected}")
            os.replace(temporary, target)
            return target
        except Exception:
            if temporary.exists():
                temporary.unlink()
            if attempt == 5:
                raise
            time.sleep(2 * attempt)
    return target


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--id", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--chunk-mib", type=int, default=32)
    args = parser.parse_args()

    _, _, total = resolve_download(args.id)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    parts = output.parent / f".{output.name}.parts"
    parts.mkdir(exist_ok=True)
    chunk_size = args.chunk_mib * 1024 * 1024
    jobs = [
        (start, min(start + chunk_size - 1, total - 1))
        for start in range(0, total, chunk_size)
    ]
    print(
        f"[range] {output.name}: {total:,} bytes, {len(jobs)} chunks, "
        f"{args.workers} workers",
        flush=True,
    )
    completed_bytes = 0
    lock = threading.Lock()
    last_report = 0.0

    def wrapped(index: int, start: int, end: int):
        nonlocal completed_bytes, last_report
        path = download_chunk(
            args.id, start, end, parts / f"{index:05d}.part"
        )
        with lock:
            completed_bytes += end - start + 1
            now = time.monotonic()
            if now - last_report >= 5 or completed_bytes == total:
                print(
                    f"[range] {completed_bytes / total:6.1%} "
                    f"({completed_bytes:,}/{total:,})",
                    flush=True,
                )
                last_report = now
        return path

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [
            pool.submit(wrapped, index, start, end)
            for index, (start, end) in enumerate(jobs)
        ]
        for future in as_completed(futures):
            future.result()

    temporary = output.with_suffix(output.suffix + ".assembling")
    with temporary.open("wb") as destination:
        for index in range(len(jobs)):
            with (parts / f"{index:05d}.part").open("rb") as source:
                while block := source.read(8 * 1024 * 1024):
                    destination.write(block)
    size = temporary.stat().st_size
    if size != total:
        raise IOError(f"assembled size {size} != {total}")
    os.replace(temporary, output)
    print(f"[ok] wrote {output} ({size:,} bytes)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
