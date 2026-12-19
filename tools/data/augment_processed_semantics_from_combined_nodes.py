"""Augment an eight-column event CSV from one UUID-indexed node table."""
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


def open_text(path: Path):
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8", errors="replace",
                         newline="")
    return path.open("rt", encoding="utf-8", errors="replace", newline="")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--nodes", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    nodes = pd.read_parquet(args.nodes)
    indexed = {
        str(row.node_uuid).upper(): row
        for row in nodes.itertuples(index=False)
        if pd.notna(row.node_uuid)
    }

    # Recover parent lineage from FORK/CLONE edges when the source entity does
    # not carry a numeric ppid.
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
            actor_node = indexed.get(actor)
            object_node = indexed.get(obj)
            actor_path = str(actor_node.path) if actor_node is not None else ""
            actor_cmdline = (
                str(actor_node.cmdline or "") if actor_node is not None else ""
            )
            if not actor_path and actor_cmdline:
                # ClearScope exposes an executable name on Subject.cmdLine but
                # generally not Subject.properties.path.
                actor_path = actor_cmdline.split()[0]
            if object_node is None:
                obj_path = ""
            elif str(row["object_type"]) == "NetFlowObject":
                obj_path = (
                    f"{object_node.src_addr}:{object_node.src_port}->"
                    f"{object_node.dst_addr}:{object_node.dst_port}"
                )
            else:
                obj_path = str(object_node.path or "")
            parent = (
                str(actor_node.parent_id or "") if actor_node is not None else ""
            ) or parent_of.get(actor, "")
            ppid = (
                str(actor_node.ppid or "") if actor_node is not None else ""
            ) or parent
            cmdline = actor_cmdline
            if actor_node is not None and "EXEC" not in str(row["action"]):
                cmdline = ""
            writer.writerow([
                row["actorID"], row["actor_type"], row["objectID"],
                row["object_type"], row["action"], row["timestamp"],
                row.get("exec", "") or "", actor_path, actor_path, obj_path,
                parent, ppid, "", cmdline,
            ])
            n += 1
    print(f"[ok] {output}: {n:,} rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
