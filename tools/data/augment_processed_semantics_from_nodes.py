"""Recover semantic columns from entity tables when raw events are unavailable.

The THEIA entity tables retain original node UUIDs, file paths, process images,
and process command lines.  This tool joins those tables to an existing
row-aligned eight-column event CSV.  Fields absent from the source entity
tables (``ppid``, ``return_value``, and ``parent_id``) remain empty and are
represented by the state's availability mask.
"""
from __future__ import annotations

import argparse
import csv
import gzip
from pathlib import Path

import pandas as pd


HEADER = [
    "actorID", "actor_type", "objectID", "object_type", "action",
    "timestamp", "exec", "path", "exec_name", "obj_path",
    "parent_id", "ppid", "return_value", "cmdline",
]


def normalize(values) -> dict[str, str]:
    return {
        str(key).upper(): str(value)
        for key, value in zip(values["node_uuid"], values["path"])
        if pd.notna(key) and pd.notna(value)
    }


def open_text(path: Path):
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8", errors="replace",
                         newline="")
    return path.open("rt", encoding="utf-8", errors="replace", newline="")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--file-nodes", required=True)
    parser.add_argument("--process-nodes", required=True)
    parser.add_argument("--netflow-nodes", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    file_rows = pd.read_parquet(args.file_nodes,
                                columns=["node_uuid", "path"])
    process_rows = pd.read_parquet(
        args.process_nodes, columns=["node_uuid", "path", "cmd"]
    )
    net_rows = pd.read_parquet(
        args.netflow_nodes,
        columns=["node_uuid", "src_addr", "src_port", "dst_addr", "dst_port"],
    )
    file_path = normalize(file_rows)
    process_path = normalize(process_rows)
    process_cmd = {
        str(key).upper(): str(value)
        for key, value in zip(process_rows["node_uuid"], process_rows["cmd"])
        if pd.notna(key) and pd.notna(value) and str(value) != "N/A"
    }
    net_path = {}
    for row in net_rows.itertuples(index=False):
        if pd.notna(row.node_uuid):
            net_path[str(row.node_uuid).upper()] = (
                f"{row.src_addr}:{row.src_port}->{row.dst_addr}:{row.dst_port}"
            )

    # Recover process-family lineage from FORK/CLONE events in the event CSV.
    # The parent UUID is used as the family key when the source table does not
    # expose the numeric parent pid.
    parent_of: dict[str, str] = {}
    with open_text(Path(args.input)) as source:
        for row in csv.DictReader(source):
            if "FORK" in str(row["action"]) or "CLONE" in str(row["action"]):
                child = str(row["objectID"]).upper()
                parent = str(row["actorID"]).upper()
                if child and parent and child != parent:
                    parent_of[child] = parent

    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open_text(Path(args.input)) as source, \
            gzip.open(output, "wt", encoding="utf-8", newline="") as target:
        reader = csv.DictReader(source)
        writer = csv.writer(target)
        writer.writerow(HEADER)
        for row in reader:
            actor = str(row["actorID"]).upper()
            obj = str(row["objectID"]).upper()
            obj_type = str(row["object_type"])
            actor_path = process_path.get(actor, "")
            if obj_type == "SUBJECT_PROCESS":
                obj_path = process_path.get(obj, "")
            elif obj_type == "NetFlowObject":
                obj_path = net_path.get(obj, "")
            else:
                obj_path = file_path.get(obj, "")
            action = str(row["action"])
            cmdline = process_cmd.get(actor, "") if "EXEC" in action else ""
            parent = parent_of.get(actor, "")
            writer.writerow([
                row["actorID"], row["actor_type"], row["objectID"],
                row["object_type"], action, row["timestamp"],
                row.get("exec", "") or "", actor_path, actor_path, obj_path,
                parent, parent, "", cmdline,
            ])
            n += 1
    print(f"[ok] {output}: {n:,} rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
