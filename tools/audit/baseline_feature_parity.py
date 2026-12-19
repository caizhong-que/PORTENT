"""Gate FLASH path recovery and document ThreaTrace feature parity."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq


PLACEHOLDERS = {"", "<none>", "none", "nan", "null", "<null>"}


def _valid_mask(values) -> np.ndarray:
    text = np.asarray(values).astype(str)
    normalized = np.char.lower(np.char.strip(text))
    return ~np.isin(normalized, list(PLACEHOLDERS))


def _scan_node_table(
    path: Path,
    value_columns: tuple[str, ...],
) -> dict:
    pf = pq.ParquetFile(path)
    total = int(pf.metadata.num_rows)
    indices = []
    path_indices = []
    counts = {column: 0 for column in value_columns}
    for batch in pf.iter_batches(
        batch_size=200_000,
        columns=["index_id", *value_columns],
    ):
        frame = batch.to_pandas()
        idx = frame["index_id"].to_numpy(dtype=np.int64)
        indices.append(idx)
        first_mask = _valid_mask(frame[value_columns[0]])
        counts[value_columns[0]] += int(first_mask.sum())
        path_indices.append(idx[first_mask])
        for column in value_columns[1:]:
            counts[column] += int(_valid_mask(frame[column]).sum())
    all_idx = np.concatenate(indices) if indices else np.empty(0, dtype=np.int64)
    path_idx = (
        np.concatenate(path_indices)
        if path_indices else np.empty(0, dtype=np.int64)
    )
    return {
        "path": str(path),
        "rows": total,
        "counts": counts,
        "fractions": {
            name: count / max(1, total)
            for name, count in counts.items()
        },
        "all_indices": all_idx,
        "path_indices": path_idx,
    }


def _sample_event_endpoint_coverage(
    path: Path,
    file_all: np.ndarray,
    file_path: np.ndarray,
    subject_all: np.ndarray,
    subject_path: np.ndarray,
    max_row_groups: int,
) -> dict:
    pf = pq.ParquetFile(path)
    groups = min(max_row_groups, pf.num_row_groups)
    selected = np.unique(
        np.linspace(0, pf.num_row_groups - 1, groups, dtype=int)
    )
    file_all = np.sort(file_all)
    file_path = np.sort(file_path)
    subject_all = np.sort(subject_all)
    subject_path = np.sort(subject_path)

    endpoints = 0
    file_endpoints = 0
    file_path_endpoints = 0
    subject_endpoints = 0
    subject_path_endpoints = 0
    sampled_rows = 0
    for group in selected:
        for batch in pf.iter_batches(
            batch_size=200_000,
            row_groups=[int(group)],
            columns=["src_index", "dst_index"],
        ):
            frame = batch.to_pandas()
            sampled_rows += len(frame)
            ids = np.concatenate([
                frame["src_index"].to_numpy(dtype=np.int64),
                frame["dst_index"].to_numpy(dtype=np.int64),
            ])
            endpoints += len(ids)
            in_file = np.isin(ids, file_all, assume_unique=False)
            in_file_path = np.isin(ids, file_path, assume_unique=False)
            in_subject = np.isin(ids, subject_all, assume_unique=False)
            in_subject_path = np.isin(
                ids, subject_path, assume_unique=False
            )
            file_endpoints += int(in_file.sum())
            file_path_endpoints += int(in_file_path.sum())
            subject_endpoints += int(in_subject.sum())
            subject_path_endpoints += int(in_subject_path.sum())
    semantic = file_endpoints + subject_endpoints
    resolved = file_path_endpoints + subject_path_endpoints
    return {
        "sampled_event_rows": sampled_rows,
        "sampled_endpoints": endpoints,
        "file_endpoints": file_endpoints,
        "file_endpoints_with_path": file_path_endpoints,
        "file_endpoint_path_fraction": (
            file_path_endpoints / max(1, file_endpoints)
        ),
        "subject_endpoints": subject_endpoints,
        "subject_endpoints_with_path": subject_path_endpoints,
        "subject_endpoint_path_fraction": (
            subject_path_endpoints / max(1, subject_endpoints)
        ),
        "semantic_endpoint_resolution_fraction": (
            resolved / max(1, semantic)
        ),
        "unresolved_semantic_endpoints": max(0, semantic - resolved),
    }


def _threatrace_parity(root: Path) -> dict:
    config = root / "baselines/PIDSMaker/config/parquet_threatrace_full.yml"
    output = root / "outputs/_baselines/threatrace_full_test_loss.parquet"
    text = config.read_text(encoding="utf-8")
    markers = {
        "parquet_source": "source: parquet" in text,
        "native_only_type_features": "used_method: only_type" in text,
        "matched_tables_dir": (
            "tables_dir: data/processed/cadets_e3_pids_full" in text
        ),
    }
    columns = pq.ParquetFile(output).schema_arrow.names
    columns_ok = columns == [
        "window_start_ns", "window_end_ns", "uuid", "score"
    ]
    return {
        "status": "PASS" if all(markers.values()) and columns_ok else "BLOCKED",
        "markers": markers,
        "output_columns": columns,
        "output_columns_ok": columns_ok,
        "note": (
            "Evaluation keys, labels, threshold and entity aggregation are "
            "matched; ThreaTrace keeps its native only-type feature pipeline."
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--tables",
        default="data/processed/cadets_e3_pids_full_sem",
    )
    parser.add_argument(
        "--out",
        default="outputs/_review_queue/audits/baseline_feature_parity",
    )
    parser.add_argument("--min-file-path", type=float, default=0.95)
    parser.add_argument("--min-subject-path", type=float, default=0.90)
    parser.add_argument("--min-endpoint", type=float, default=0.95)
    parser.add_argument("--event-row-groups", type=int, default=24)
    parser.add_argument(
        "--accept-flash-lower-bound",
        action="store_true",
        help=(
            "allow the matched comparison to continue while explicitly "
            "labelling FLASH as a path-incomplete lower bound"
        ),
    )
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    tables = root / args.tables

    file_stats = _scan_node_table(
        tables / "file_node_table.parquet", ("path",)
    )
    subject_stats = _scan_node_table(
        tables / "subject_node_table.parquet", ("path", "cmd_line")
    )
    endpoint_stats = _sample_event_endpoint_coverage(
        tables / "event_table.parquet",
        file_stats["all_indices"],
        file_stats["path_indices"],
        subject_stats["all_indices"],
        subject_stats["path_indices"],
        args.event_row_groups,
    )
    threatrace = _threatrace_parity(root)
    checks = {
        "file_path_fraction": (
            file_stats["fractions"]["path"] >= args.min_file_path
        ),
        "subject_path_fraction": (
            subject_stats["fractions"]["path"] >= args.min_subject_path
        ),
        "event_endpoint_resolution": (
            endpoint_stats["semantic_endpoint_resolution_fraction"]
            >= args.min_endpoint
        ),
    }
    flash_paths_complete = all(checks.values())
    if threatrace["status"] != "PASS":
        status = "BLOCKED"
    elif flash_paths_complete:
        status = "PASS"
    elif args.accept_flash_lower_bound:
        status = "PASS_WITH_LIMITATION"
    else:
        status = "BLOCKED"
    if status == "BLOCKED":
        decision = (
            "BLOCKED: restore file/object paths or explicitly accept the "
            "documented FLASH lower-bound protocol."
        )
    elif status == "PASS_WITH_LIMITATION":
        decision = (
            "PASS_WITH_LIMITATION: continue the matched-key comparison, but "
            "label FLASH as a path-incomplete lower bound. Do not describe it "
            "as a fully matched upper bound."
        )
    else:
        decision = "PASS: FLASH full-path run may proceed."
    report = {
        "status": status,
        "flash_paths_complete": flash_paths_complete,
        "flash_comparison_scope": (
            "fully_matched"
            if flash_paths_complete
            else "lower_bound_path_incomplete"
        ),
        "flash_gate": {
            "checks": checks,
            "thresholds": {
                "file_path": args.min_file_path,
                "subject_path": args.min_subject_path,
                "event_endpoint": args.min_endpoint,
            },
            "file_nodes": {
                "rows": file_stats["rows"],
                "path_fraction": file_stats["fractions"]["path"],
            },
            "subject_nodes": {
                "rows": subject_stats["rows"],
                **subject_stats["fractions"],
            },
            "event_endpoints": endpoint_stats,
        },
        "threatrace": threatrace,
        "decision": decision,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    lines = [
        "# Baseline feature parity gate",
        "",
        f"Status: **{status}**.",
        "",
        "| Check | Value | Threshold | Result |",
        "|---|---:|---:|---|",
        f"| File node path | "
        f"{report['flash_gate']['file_nodes']['path_fraction']:.2%} | "
        f"{args.min_file_path:.0%} | "
        f"{'PASS' if checks['file_path_fraction'] else 'BLOCKED'} |",
        f"| Subject node path | "
        f"{report['flash_gate']['subject_nodes']['path']:.2%} | "
        f"{args.min_subject_path:.0%} | "
        f"{'PASS' if checks['subject_path_fraction'] else 'BLOCKED'} |",
        f"| Event semantic endpoint | "
        f"{endpoint_stats['semantic_endpoint_resolution_fraction']:.2%} | "
        f"{args.min_endpoint:.0%} | "
        f"{'PASS' if checks['event_endpoint_resolution'] else 'BLOCKED'} |",
        "",
        f"ThreaTrace parity: **{threatrace['status']}**.",
        "",
        report["decision"],
    ]
    out.with_suffix(".md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    print(f"[{status.lower()}] wrote {out.with_suffix('.json')}")
    return 0 if status in ("PASS", "PASS_WITH_LIMITATION") else 2


if __name__ == "__main__":
    raise SystemExit(main())
