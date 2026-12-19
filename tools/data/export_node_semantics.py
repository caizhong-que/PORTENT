"""Export UUID-indexed entity semantics from a raw CDM JSON or tar member."""
from __future__ import annotations

import argparse
import io
import json
import tarfile
from pathlib import Path

import pandas as pd


KEY = "com.bbn.tc.schema.avro.cdm18."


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


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", required=True)
    parser.add_argument("--member", default="")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    raw, archive = open_raw(Path(args.raw), args.member or None)
    rows = []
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
                node_uuid = uuid_of(value.get("uuid"))
                if not node_uuid:
                    continue
                row = {
                    "node_uuid": node_uuid,
                    "node_kind": kind,
                    "path": "",
                    "cmdline": "",
                    "parent_id": "",
                    "ppid": "",
                    "src_addr": "",
                    "src_port": None,
                    "dst_addr": "",
                    "dst_port": None,
                }
                if kind == "FileObject":
                    props = properties_map(
                        (value.get("baseObject") or {}).get("properties")
                    )
                    file_path = props.get("filename", props.get("path"))
                    if file_path is not None:
                        row["path"] = str(unwrap(file_path))
                elif kind == "Subject":
                    props = properties_map(value.get("properties"))
                    if props.get("path") is not None:
                        row["path"] = str(unwrap(props["path"]))
                    if value.get("cmdLine") is not None:
                        row["cmdline"] = str(
                            unwrap(value["cmdLine"])
                        ).replace("\n", " ")
                    row["parent_id"] = uuid_of(value.get("parentSubject"))
                    if props.get("ppid") is not None:
                        row["ppid"] = str(unwrap(props["ppid"]))
                elif kind == "NetFlowObject":
                    row["src_addr"] = str(value.get("localAddress") or "")
                    row["src_port"] = value.get("localPort")
                    row["dst_addr"] = str(value.get("remoteAddress") or "")
                    row["dst_port"] = value.get("remotePort")
                rows.append(row)
    finally:
        raw.close()
        if archive is not None:
            archive.close()

    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(output, index=False)
    print(f"[ok] {output}: {len(rows):,} entities")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
