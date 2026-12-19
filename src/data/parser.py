"""Streaming parsers for DARPA E3 (CDM/JSON) and OpTC (eCAR/JSON) audit logs.

Both parsers yield normalized `Event` objects lazily so we never hold the full
corpus in memory. Field mappings follow the public CDM and OpTC eCAR schemas.
If your specific dump uses different key names, adjust the mappings below.

CRITICAL: These parsers read RAW records only. Attack labels are never read
here. Labels live in a separate ground-truth file and are loaded exclusively
by the evaluation step (Section 5.3).
"""
from __future__ import annotations

import gzip
import io
import json
import os
import csv
from typing import Iterator

from tqdm.auto import tqdm

from ..common.types import Event


def _open_maybe_gzip(path: str) -> io.TextIOBase:
    if path.endswith(".gz"):
        return io.TextIOWrapper(gzip.open(path, "rb"), encoding="utf-8")
    return open(path, "r", encoding="utf-8")


def _iter_jsonl(path: str) -> Iterator[dict]:
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Raw audit file not found: {path}\n"
            f"Place the DARPA E3 / OpTC JSONL (or .gz) dump at this location. "
            f"The pipeline will not fabricate data."
        )
    with _open_maybe_gzip(path) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue


def _unwrap_uuid(value):
    if isinstance(value, dict):
        inner = value.get(
            "com.bbn.tc.schema.avro.cdm18.UUID",
            value.get("UUID", value.get("uuid")),
        )
        return inner
    return value


# --------------------------------------------------------------------------- #
# DARPA E3 (CDM) parser
# --------------------------------------------------------------------------- #
class E3Parser:
    """Two-pass streaming parser for CDM.

    Pass 1 (index): collect UUID -> (type, short-name) for Subject/FileObject/
    NetFlowObject/etc. Pass 2 (events): emit normalized Events.
    """

    def __init__(self, path: str, host: str = "e3",
                 index_path: str | None = None):
        self.path = path
        self.host = host
        self.index_path = index_path
        self._uuid_type: dict[str, str] = {}

    def _index_entities(self) -> None:
        if self.index_path:
            try:
                with open(self.index_path, "r", encoding="utf-8") as fh:
                    cached = json.load(fh)
                stat = os.stat(self.path)
                if (
                    cached.get("source") == os.path.abspath(self.path)
                    and cached.get("size") == stat.st_size
                    and cached.get("mtime") == stat.st_mtime
                ):
                    self._uuid_type = dict(cached["types"])
                    return
            except (OSError, ValueError, KeyError):
                pass

        iterator = tqdm(
            _iter_jsonl(self.path),
            desc=f"[e3] index {os.path.basename(self.path)}",
            unit="line",
            leave=False,
        )
        for rec in iterator:
            datum = rec.get("datum", rec)
            if not isinstance(datum, dict):
                continue
            for cdm_key, val in datum.items():
                if not isinstance(val, dict):
                    continue
                key = str(cdm_key).split(".")[-1]
                if key in (
                    "Subject", "FileObject", "NetFlowObject",
                    "SrcSinkObject", "UnnamedPipeObject",
                    "MemoryObject", "Principal", "RegistryKeyObject",
                ):
                    uuid = _unwrap_uuid(val.get("uuid"))
                    if uuid is None:
                        continue
                    etype = val.get("type") or key
                    self._uuid_type[str(uuid).upper()] = str(etype)

        if self.index_path:
            stat = os.stat(self.path)
            directory = os.path.dirname(self.index_path)
            if directory:
                os.makedirs(directory, exist_ok=True)
            with open(self.index_path, "w", encoding="utf-8") as fh:
                json.dump(
                    {
                        "source": os.path.abspath(self.path),
                        "size": stat.st_size,
                        "mtime": stat.st_mtime,
                        "types": self._uuid_type,
                    },
                    fh,
                )

    def _resolve(self, uuid) -> tuple[str, str]:
        uuid = _unwrap_uuid(uuid)
        if uuid is None:
            return "<NULL>", "<UNK>"
        uuid = str(uuid).upper()
        return uuid, self._uuid_type.get(uuid, "<UNK>")

    def events(self) -> Iterator[Event]:
        self._index_entities()
        order = 0
        for rec in _iter_jsonl(self.path):
            datum = rec.get("datum", rec)
            if not isinstance(datum, dict):
                continue
            for cdm_key, val in datum.items():
                if str(cdm_key).split(".")[-1] != "Event" or not isinstance(val, dict):
                    continue
                rel = str(val.get("type", "<UNK>"))
                ts_nanos = val.get("timestampNanos", 0)
                if isinstance(ts_nanos, dict):
                    ts_nanos = ts_nanos.get("long", ts_nanos.get("int", 0))
                ts = float(ts_nanos) / 1e9 if ts_nanos else 0.0
                subj = val.get("subject", {})
                po = val.get("predicateObject", {})
                src, src_t = self._resolve(subj)
                dst, dst_t = self._resolve(po)
                path_attr = ""
                props = val.get("properties", {})
                if isinstance(props, dict):
                    inner = props.get("map", props)
                    if isinstance(inner, dict):
                        path_attr = str(
                            inner.get("exec", inner.get("path", ""))
                        )
                order += 1
                yield Event(
                    src=src, rel=rel, dst=dst, timestamp=ts,
                    attr=path_attr, src_type=src_t, dst_type=dst_t,
                    host=self.host, order=order,
                )


class EdgeCsvParser:
    """Fast parser for the project's processed edge CSV format."""

    def __init__(self, path: str, host: str = "e3"):
        self.path = path
        self.host = host

    def events(self) -> Iterator[Event]:
        opener = gzip.open if str(self.path).endswith(".gz") else open
        with opener(self.path, "rt", encoding="utf-8", newline="") as handle:
            for index, row in enumerate(csv.DictReader(handle)):
                src = str(row.get("actorID") or "").upper()
                dst = str(row.get("objectID") or "").upper()
                if not src or not dst:
                    continue
                yield Event(
                    src=src,
                    rel=str(row.get("action") or "UNKNOWN").upper(),
                    dst=dst,
                    timestamp=int(row.get("timestamp") or 0) / 1e9,
                    attr=str(
                        row.get("path")
                        or row.get("exec")
                        or ""
                    ),
                    src_type=str(
                        row.get("actor_type") or "PROCESS"
                    ).upper(),
                    dst_type=str(
                        row.get("object_type") or "UNKNOWN"
                    ).upper(),
                    host=self.host,
                    obj_path=str(row.get("obj_path") or ""),
                    parent_id=str(row.get("parent_id") or "").upper(),
                    ppid=str(row.get("ppid") or ""),
                    return_value=str(
                        row.get("return_value")
                        or row.get("returnValue")
                        or ""
                    ),
                    cmdline=str(row.get("cmdline") or ""),
                    order=index,
                )


# --------------------------------------------------------------------------- #
# DARPA OpTC (eCAR) parser
# --------------------------------------------------------------------------- #
_OPTC_OBJ_KEY = "object"
_OPTC_ACTION_KEY = "action"


class OpTCParser:
    """Streaming parser for OpTC eCAR JSON records."""

    def __init__(self, path: str):
        self.path = path

    def events(self) -> Iterator[Event]:
        order = 0
        for rec in _iter_jsonl(self.path):
            obj_type = str(rec.get(_OPTC_OBJ_KEY, "<UNK>"))
            action = str(rec.get(_OPTC_ACTION_KEY, "<UNK>"))
            rel = f"{obj_type}:{action}"
            actor = str(rec.get("actorID", rec.get("actor_id", "<NULL>")))
            objid = str(rec.get("objectID", rec.get("object_id", "<NULL>")))
            host = str(rec.get("hostname", rec.get("host", "<UNK>")))
            ts_raw = rec.get("timestamp", 0)
            ts = _parse_optc_ts(ts_raw)
            props = rec.get("properties", {}) or {}
            attr = str(
                props.get("image_path")
                or props.get("file_path")
                or props.get("command_line", "")
            )
            order += 1
            yield Event(
                src=actor, rel=rel, dst=objid, timestamp=ts,
                attr=attr, src_type="PROCESS", dst_type=obj_type,
                host=host, order=order,
            )


def _parse_optc_ts(raw) -> float:
    if isinstance(raw, (int, float)):
        # OpTC uses ISO strings usually; numeric fallback assumes ms.
        return float(raw) / 1000.0 if raw > 1e12 else float(raw)
    if isinstance(raw, str):
        from datetime import datetime
        try:
            return datetime.fromisoformat(raw.replace("Z", "+00:00")).timestamp()
        except ValueError:
            return 0.0
    return 0.0


# --------------------------------------------------------------------------- #
# Dispatch
# --------------------------------------------------------------------------- #
_E3_SOURCES = {"cadets", "trace", "theia", "fivedirections"}


def stream_events(dataset: str, path: str,
                  entity_index_path: str | None = None,
                  data_format: str = "") -> Iterator[Event]:
    dataset = dataset.lower()
    if data_format == "e3-csv":
        return EdgeCsvParser(path, host=dataset).events()
    if dataset in _E3_SOURCES:
        return E3Parser(path, host=dataset,
                        index_path=entity_index_path).events()
    if dataset == "optc":
        return OpTCParser(path).events()
    raise ValueError(f"Unknown dataset '{dataset}'.")
