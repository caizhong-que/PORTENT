# Tools

All commands are intended to be run from the repository root with
`python tools/<group>/<script>.py`. Paths supplied in configs and commands
should be relative to the repository or to an explicit external data mount.

## `data/`

Data preparation helpers for compact edge CSVs, deduplication, graph
normalization, semantic-column augmentation, stage files, and external dataset
conversion. The main entry point for CADETS CDM chunks is
`tools/data/raw_to_edge_csv.py`.

Raw and processed data are not distributed with this repository. Inspect each
script's `--help` output and verify output names against the selected YAML
configuration.

## `eval/`

Evaluation and reporting utilities, including:

- paired cluster bootstrap and confidence intervals;
- node-window and entity operating points, precision/recall/F1, and ADP;
- calibration variants and availability analyses;
- common-key construction and coverage audits;
- top-k delay, online efficiency, and end-to-end queue audits.

Most scripts consume prediction tables produced by `run.py`. They do not
contain result values or labels from the paper.

## `audit/`

Independent protocol checks for online feature visibility and baseline
feature parity.

## `bench/`

Ingestion and window-construction latency measurement used to separate parsing
cost from model scoring.

## `analysis/`

Selected attribution analyses that operate on frozen model outputs, including:

- same-checkpoint behavior-state attribution and dimension-matched controls;
- incremental sequence/graph prediction branches;
- staging-component and transition-feature ablations;
- the SC/SC+Seq/SC+Graph factorial analysis;
- six-way ablation summaries.

These scripts expect prediction or component files produced by the corresponding
experiments; those artifacts are not included in the repository.

## Compatibility shims

`tools/aggregate_runs.py` and `tools/bootstrap_ci.py` preserve the imports used
by the historical test suite. The implementations live under `tools/eval/`.
