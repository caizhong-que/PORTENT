from __future__ import annotations

import json

from src.data.parser import E3Parser, OpTCParser
from src.data.parser import EdgeCsvParser


def test_e3_parser_streams_events(tmp_path):
    path = tmp_path / "cadets.jsonl"
    path.write_text(
        json.dumps({
            "datum": {
                "com.bbn.tc.schema.avro.cdm18.Subject": {
                    "uuid": "S1",
                    "type": "SUBJECT",
                },
                "com.bbn.tc.schema.avro.cdm18.FileObject": {
                    "uuid": "F1",
                    "type": "FILE_OBJECT",
                },
                "com.bbn.tc.schema.avro.cdm18.Event": {
                    "type": "OPEN",
                    "timestampNanos": 1000000000,
                    "subject": {"com.bbn.tc.schema.avro.cdm18.UUID": "S1"},
                    "predicateObject": {"com.bbn.tc.schema.avro.cdm18.UUID": "F1"},
                },
            }
        }) + "\n",
        encoding="utf-8",
    )
    events = list(E3Parser(str(path), host="cadets").events())
    assert len(events) == 1
    assert events[0].src == "S1"
    assert events[0].dst == "F1"
    assert events[0].rel == "OPEN"
    assert events[0].timestamp == 1.0


def test_optc_parser_streams_events(tmp_path):
    path = tmp_path / "optc.jsonl"
    path.write_text(
        json.dumps({
            "object": "FILE",
            "action": "CREATE",
            "actorID": "P1",
            "objectID": "F1",
            "hostname": "h1",
            "timestamp": "2019-09-23T11:23:14.123-04:00",
            "properties": {"file_path": "/tmp/x"},
        }) + "\n",
        encoding="utf-8",
    )
    events = list(OpTCParser(str(path)).events())
    assert len(events) == 1
    assert events[0].rel == "FILE:CREATE"
    assert events[0].attr == "/tmp/x"


def test_e3_parser_index_cache(tmp_path):
    path = tmp_path / "cadets.jsonl"
    path.write_text(
        json.dumps({
            "datum": {
                "com.bbn.tc.schema.avro.cdm18.Subject": {
                    "uuid": "S1",
                    "type": "SUBJECT",
                },
                "com.bbn.tc.schema.avro.cdm18.Event": {
                    "type": "OPEN",
                    "timestampNanos": 1000000000,
                    "subject": {"com.bbn.tc.schema.avro.cdm18.UUID": "S1"},
                    "predicateObject": {
                        "com.bbn.tc.schema.avro.cdm18.UUID": "F1"
                    },
                },
            }
        }) + "\n",
        encoding="utf-8",
    )
    index = tmp_path / "uuid_types.json"
    first = list(E3Parser(str(path), host="cadets",
                          index_path=str(index)).events())
    assert index.exists()
    second = list(E3Parser(str(path), host="cadets",
                           index_path=str(index)).events())
    assert first == second


def test_edge_csv_parser(tmp_path):
    path = tmp_path / "events.csv"
    path.write_text(
        "actorID,actor_type,objectID,object_type,action,timestamp,exec,path\n"
        "P1,PROCESS,F1,FILE,OPEN,1000000000,python,/tmp/x\n",
        encoding="utf-8",
    )
    events = list(EdgeCsvParser(str(path), host="cadets").events())
    assert len(events) == 1
    assert events[0].src == "P1"
    assert events[0].dst == "F1"
    assert events[0].timestamp == 1.0
