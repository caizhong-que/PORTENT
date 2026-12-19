"""Append semantic event fields to an existing row-aligned provenance CSV.

This tool is for processed datasets whose original exporter discarded
``predicateObjectPath``, ``ppid``, ``return_value``, and ``cmdLine``.  It streams
the raw CDM and the processed CSV together and refuses to write if their event
keys diverge.  Existing eight columns are preserved, so node and edge identity
remain unchanged.

Usage:
    python tools/data/augment_processed_semantics.py \
        --raw raw.json --input processed.csv.gz --out semantic.csv.gz \
        [--start-ns LO --end-ns HI]
"""
from __future__ import annotations

import argparse
import csv
import gzip
import io
import json
import tarfile
from pathlib import Path

KEY = "com.bbn.tc.schema.avro.cdm18."
HEADER = [
    "actorID", "actor_type", "objectID", "object_type", "action",
    "timestamp", "exec", "path", "exec_name", "obj_path",
    "parent_id", "ppid", "return_value", "cmdline",
]


def unwrap(value):
    if isinstance(value, dict):
        for key in ("string", "bytes", "value"):
            if key in value:
                return value[key]
        return next(iter(value.values()), "")
    return value


def uuid_of(value) -> str:
    if isinstance(value, dict):
        for key, item in value.items():
            if "UUID" in str(key).upper():
                return str(item).upper()
        value = next(iter(value.values()), "")
    return str(value or "").upper()


def property_value(props, name: str) -> str:
    if isinstance(props, dict) and props.get(name) is not None:
        return str(unwrap(props.get(name))).replace("\n", " ")
    return ""


def properties_map(value) -> dict:
    if not isinstance(value, dict):
        return {}
    props = value.get("map")
    return props if isinstance(props, dict) else {}


def open_raw(path: Path, member: str | None):
    if member:
        archive = tarfile.open(path, "r:gz")
        extracted = archive.extractfile(member)
        if extracted is None:
            archive.close()
            raise ValueError(f"missing raw member: {member}")
        return io.TextIOWrapper(
            extracted, encoding="utf-8", errors="replace"
        ), archive
    return path.open("rt", encoding="utf-8", errors="replace"), None


def close_raw(handle, archive):
    handle.close()
    if archive is not None:
        archive.close()


def build_entity_index(path: Path, member: str | None = None):
    """Index entity-side paths and process lineage in one raw-CDM pass."""
    object_paths: dict[str, str] = {}
    subject_parent: dict[str, str] = {}
    subject_ppid: dict[str, str] = {}
    subject_cmdline: dict[str, str] = {}
    subject_exec: dict[str, str] = {}
    raw, archive = open_raw(path, member)
    try:
        for line in raw:
            if KEY + "Event" in line:
                continue
            try:
                datum = json.loads(line).get("datum") or {}
            except json.JSONDecodeError:
                continue
            for cdm_key, value in datum.items():
                kind = str(cdm_key).split(".")[-1]
                if not isinstance(value, dict) or kind == "Event":
                    continue
                uuid = uuid_of(value.get("uuid"))
                if not uuid:
                    continue
                if kind == "FileObject":
                    filename = properties_map(
                        (value.get("baseObject") or {}).get("properties")
                    ).get("filename")
                    if filename is not None:
                        object_paths[uuid] = str(unwrap(filename))
                elif kind == "Subject":
                    parent = uuid_of(value.get("parentSubject"))
                    if parent:
                        subject_parent[uuid] = parent
                    props = properties_map(value.get("properties"))
                    if props.get("ppid") is not None:
                        subject_ppid[uuid] = str(unwrap(props["ppid"]))
                    if props.get("path") is not None:
                        subject_exec[uuid] = str(unwrap(props["path"]))
                    if value.get("cmdLine") is not None:
                        subject_cmdline[uuid] = str(
                            unwrap(value["cmdLine"])
                        ).replace("\n", " ")
    finally:
        close_raw(raw, archive)
    return object_paths, subject_parent, subject_ppid, subject_cmdline, subject_exec


def open_text(path: Path):
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8", errors="replace",
                         newline="")
    return path.open("rt", encoding="utf-8", errors="replace", newline="")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", required=True, nargs="+")
    parser.add_argument("--raw-member", default="",
                        help="member inside a tar.gz archive")
    parser.add_argument("--input", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--start-ns", type=int, default=0)
    parser.add_argument("--end-ns", type=int, default=0)
    parser.add_argument("--input-skip", type=int, default=0,
                        help="skip this many processed rows before matching")
    parser.add_argument("--limit", type=int, default=0,
                        help="stop after this many matched events")
    args = parser.parse_args()

    raw_paths = [Path(item) for item in args.raw]
    input_path = Path(args.input)
    output_path = Path(args.out)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    lo = args.start_ns or None
    hi = args.end_ns or None
    object_paths: dict[str, str] = {}
    subject_parent: dict[str, str] = {}
    subject_ppid: dict[str, str] = {}
    subject_cmdline: dict[str, str] = {}
    subject_exec: dict[str, str] = {}
    member = args.raw_member or None
    if member and len(raw_paths) != 1:
        raise ValueError("--raw-member requires exactly one --raw archive")
    for raw_path in raw_paths:
        paths, parents, ppids, cmdlines, execs = build_entity_index(
            raw_path, member
        )
        object_paths.update(paths)
        subject_parent.update(parents)
        subject_ppid.update(ppids)
        subject_cmdline.update(cmdlines)
        subject_exec.update(execs)

    matched = 0
    with open_text(input_path) as processed:
        reader = csv.DictReader(processed)
        for _ in range(args.input_skip):
            if next(reader, None) is None:
                raise ValueError("input-skip exceeds processed CSV length")
        next_row = next(reader, None)
        stopped = False
        with gzip.open(output_path, "wt", encoding="utf-8", newline="") as out:
            writer = csv.writer(out)
            writer.writerow(HEADER)
            for raw_path in raw_paths:
                if stopped:
                    break
                raw, archive = open_raw(raw_path, member)
                try:
                    for line in raw:
                        if KEY + "Event" not in line:
                            continue
                        try:
                            event = json.loads(line)["datum"][KEY + "Event"]
                        except (json.JSONDecodeError, KeyError):
                            continue
                        timestamp = int(event.get("timestampNanos") or 0)
                        if (lo is not None and timestamp < lo) or (
                                hi is not None and timestamp > hi):
                            continue
                        if next_row is None:
                            raise ValueError(
                                "raw stream has more in-range events"
                            )

                        actor = uuid_of(event.get("subject")) or "<NULL>"
                        obj = uuid_of(event.get("predicateObject")) or "<NULL>"
                        action = str(event.get("type") or "UNKNOWN")
                        expected = (
                            str(next_row["actorID"]).upper(),
                            str(next_row["objectID"]).upper(),
                            str(next_row["action"]),
                            str(next_row["timestamp"]),
                        )
                        observed = (actor, obj, action, str(timestamp))
                        if observed != expected:
                            raise ValueError(
                                f"row {matched + 1} mismatch: "
                                f"{observed} != {expected}"
                            )

                        props = properties_map(event.get("properties"))
                        object_path = event.get("predicateObjectPath") or \
                            event.get("predicateObject2Path")
                        if object_path is None:
                            object_path = object_paths.get(obj)
                        event_ppid = property_value(props, "ppid") or \
                            subject_ppid.get(actor, "")
                        event_return = property_value(props, "return_value") or \
                            property_value(props, "rc")
                        event_cmdline = property_value(props, "cmdLine")
                        if not event_cmdline and "EXEC" in action:
                            event_cmdline = subject_cmdline.get(actor, "")
                        writer.writerow([
                            next_row["actorID"], next_row["actor_type"],
                            next_row["objectID"], next_row["object_type"],
                            next_row["action"], next_row["timestamp"],
                            next_row.get("exec", ""), next_row.get("path", ""),
                            subject_exec.get(actor, ""),
                            str(unwrap(object_path))
                            if object_path is not None else "",
                            subject_parent.get(actor, ""), event_ppid,
                            event_return, event_cmdline,
                        ])
                        matched += 1
                        next_row = next(reader, None)
                        if args.limit and matched >= args.limit:
                            stopped = True
                            break
                finally:
                    close_raw(raw, archive)

        if not args.limit and next_row is not None:
            raise ValueError("processed CSV has more rows than the raw stream")

    print(f"[ok] {output_path}: {matched:,} row-aligned events "
          f"from {len(raw_paths)} raw shard(s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
