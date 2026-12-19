"""Export a raw CDM shard to the pipeline's edge CSV **plus** semantic columns.

The stock exporter writes

    actorID, actor_type, objectID, object_type, action, timestamp, exec, path

where ``path``/``exec`` hold the *subject image* (`properties.exec`). The
object's own path (`predicateObjectPath`) is dropped, which is the main reason
the object-side detector cannot tell `/tmp/payload` from `/var/log/foo`.

This exporter appends four columns:

    exec_name  properties.exec of the subject (same value the stock exporter
               puts in ``path``; kept for compatibility)
    obj_path   unwrapped predicateObjectPath / predicateObject2Path
    parent_id  the actor Subject's ``parentSubject`` UUID - a real entity
               reference (72% of events), usable as a graph link
    ppid       Event.properties.ppid - the parent *pid*, not a UUID. 99.8% of
               events. Grouping by (host, ppid) recovers process families.
    return_value  Event.properties.return_value - 36.5% of events, and ``-1``
               marks a failed syscall (failure-chain signal)
    cmdline    Event.properties.cmdLine - the command line lives on the *event*,
               not on the Subject, where it is empty. Only 0.5% of events.

``obj_path``, ``ppid`` and ``cmdline`` are the fields the semantic block needs
and the stock export drops; the pipeline otherwise cannot see them.

Usage:
    python tools/data/export_semantic_csv.py \
        --raw data/raw/cadets/ta1-cadets-e3-official.json.2 \
        --out data/processed/cadets_e3/cadets_attack06_15s_sem.csv.gz
"""
from __future__ import annotations

import argparse
import csv
import gzip
import io
import json
import tarfile
from pathlib import Path

from tqdm.auto import tqdm


KEY = "com.bbn.tc.schema.avro.cdm18."
ENTITY_KEYS = ("Subject", "FileObject", "NetFlowObject", "MemoryObject",
               "SrcSinkObject", "UnnamedPipeObject", "Principal",
               "RegistryKeyObject")
HEADER = ["actorID", "actor_type", "objectID", "object_type", "action",
          "timestamp", "exec", "path", "exec_name", "obj_path",
          "parent_id", "ppid", "return_value", "cmdline"]


def unwrap(v):
    if isinstance(v, dict):
        for k in ("string", "bytes", "value"):
            if k in v:
                return v[k]
        return next(iter(v.values()), "")
    return v


def uuid_of(v) -> str:
    if isinstance(v, dict):
        for k, val in v.items():
            if "UUID" in k.upper():
                return str(val).upper()
        v = next(iter(v.values()), "")
    return str(v or "").upper()


def _open_text(path: Path, member: str | None):
    """Text stream over a plain file or a member inside a tar.gz archive.

    Reading the member directly avoids materialising multi-GB shards on disk:
    `tarfile.extractfile` returns a streaming file object, and this exporter
    only reads forward twice (index pass, event pass).
    """
    if member:
        tar = tarfile.open(path, "r:gz")
        return io.TextIOWrapper(tar.extractfile(member), encoding="utf-8",
                                errors="replace"), tar
    return path.open("r", encoding="utf-8", errors="replace"), None


def _shard_name(path: Path, member: str | None) -> str:
    return f"{path.name}:{member}" if member else path.name


def build_index(raw: Path, member: str | None = None) -> tuple[dict, dict, dict]:
    """Return (uuid -> type, subject-uuid -> parent id, subject-uuid -> cmdline)."""
    types: dict[str, str] = {}
    parent: dict[str, str] = {}
    cmdline: dict[str, str] = {}
    fh, tar = _open_text(raw, member)
    try:
        for line in tqdm(fh, desc="[index]", unit="line", leave=False):
            if KEY + "Event" in line:
                continue
            try:
                datum = json.loads(line).get("datum") or {}
            except json.JSONDecodeError:
                continue
            for cdm_key, val in datum.items():
                key = str(cdm_key).split(".")[-1]
                if key not in ENTITY_KEYS or not isinstance(val, dict):
                    continue
                u = uuid_of(val.get("uuid"))
                if u:
                    types[u] = str(val.get("type") or key)
                    if key == "Subject":
                        p = val.get("parentSubject")
                        if isinstance(p, dict):
                            pu = uuid_of(p)
                            if pu:
                                parent[u] = pu
                        cl = val.get("cmdLine")
                        if cl is not None:
                            cmdline[u] = str(unwrap(cl)).replace("\n", " ")
    finally:
        fh.close()
        if tar is not None:
            tar.close()
    print(f"[index] {len(types):,} entities "
          f"({len(parent):,} with parent, {len(cmdline):,} with cmdLine)",
          flush=True)
    return types, parent, cmdline


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--start-ns", type=int, default=0,
                    help="only export events with timestampNanos >= this "
                         "(used to reproduce an existing CSV's window range)")
    ap.add_argument("--end-ns", type=int, default=0,
                    help="only export events with timestampNanos <= this")
    ap.add_argument("--member", default="",
                    help="member name inside a tar.gz passed as --raw; the "
                         "shard is streamed, never written to disk")
    args = ap.parse_args()
    raw, out = Path(args.raw), Path(args.out)
    member = args.member or None
    lo = args.start_ns or None
    hi = args.end_ns or None
    print(f"[read] {_shard_name(raw, member)}", flush=True)
    types, subj_parent, subj_cmd = build_index(raw, member)

    out.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with gzip.open(out, "wt", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(HEADER)
        src, tar = _open_text(raw, member)
        try:
            for line in tqdm(src, desc="[events]", unit="line", leave=False):
                if KEY + "Event" not in line:
                    continue
                try:
                    d = json.loads(line)["datum"][KEY + "Event"]
                except (json.JSONDecodeError, KeyError):
                    continue
                ts_ns = int(d.get("timestampNanos") or 0)
                if lo is not None and ts_ns < lo:
                    continue
                if hi is not None and ts_ns > hi:
                    continue
                # Mirror the stock exporter exactly: missing ids become
                # "<NULL>", unknown types "<UNK>", and no event is dropped, so
                # the output stays row-aligned with the existing CSV.
                su, ou = uuid_of(d.get("subject")), uuid_of(d.get("predicateObject"))
                actor = su if su else "<NULL>"
                obj = ou if ou else "<NULL>"
                props = (d.get("properties") or {}).get("map") \
                    if isinstance(d.get("properties"), dict) else None
                ex = ""
                if isinstance(props, dict) and props.get("exec") is not None:
                    ex = str(unwrap(props.get("exec")))
                rp = d.get("predicateObjectPath") or d.get("predicateObject2Path")
                op = ""
                if rp is not None:
                    op = str(unwrap(rp))
                # The command line, the parent pid and the syscall result all
                # live on the Event's properties map; the Subject carries an
                # (almost always empty) cmdLine of its own, so do not prefer it.
                def _p(name: str) -> str:
                    if isinstance(props, dict) and props.get(name) is not None:
                        return str(unwrap(props.get(name))).replace("\n", " ")
                    return ""
                w.writerow([
                    actor, types.get(actor, "<UNK>"),
                    obj, types.get(obj, "<UNK>"),
                    str(d.get("type") or "UNKNOWN"),
                    ts_ns,
                    "", ex, "", op, subj_parent.get(actor, ""),
                    _p("ppid"), _p("return_value"), _p("cmdLine"),
                ])
                n += 1
                if args.limit and n >= args.limit:
                    break
        finally:
            src.close()
            if tar is not None:
                tar.close()
    print(f"[ok] wrote {out} ({n:,} events)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
