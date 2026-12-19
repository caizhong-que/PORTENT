# PORTENT Research Artifact

## Purpose

This repository is the code and model artifact accompanying the PORTENT
manuscript. Its purpose is to expose the implemented method, the controlled
configuration protocol, and the evaluation primitives needed to inspect and
repeat the CADETS E3 experiments.

The artifact does not claim to be a self-contained copy of every input or
result in the manuscript. Licensing, size, and external-project dependencies
prevent several materials from being redistributed.

## Included software

### Model and pipeline

- `run.py`: end-to-end training, benign calibration, inference, scoring, and
  evaluation;
- `src/data/`: streaming source parsers, edge-CSV parsing, vocabulary
  construction, and chronological windowing;
- `src/models/`: causal sequence prediction, masked-graph prediction,
  node-type classification, semantic state, cumulative state, mid-rank
  calibration, and optional forecasting;
- `src/cache/`: optional layerwise cache used by cache audits;
- `src/eval/`: label-independent evaluation primitives and metrics;
- `compute_adp.py`: ADP calculation from predictions.

### Controlled experiments

`configs/cadets_e3/` contains configurations for:

- CADETS E3 attack dates 4/06, 4/12, and 4/13;
- branches `nodetype`, `seq`, `graph`, `seq_graph`,
  `seq_graph_context`, and `full`;
- random seeds 17, 29, and 41 through the command-line `--seed` override.

Each config records window length, graph-history length, model size, state
components, aggregation mode, optimization parameters, dataset paths, and
chronological split fractions.

### Reproduction utilities

- `tools/data/`: streaming CDM-to-edge-CSV conversion, exact duplicate
  removal, normalization, and semantic-column export;
- `tools/eval/`: aggregation, paired cluster bootstrap, calibration
  variants, queue audits, and ADP calculation;
- `tools/audit/`: static and executable checks of online visibility;
- `tools/bench/`: parsing and window-construction timing;
- `tools/analysis/`: selected frozen-output analyses for the six-branch
  comparison, behavior-state attribution, prediction-branch increment,
  staging components, and transition features.

## Material not included

### Restricted or large data

The repository excludes:

- raw DARPA CDM files;
- processed edge CSVs and semantic entity tables;
- event labels and attack-stage files;
- trained checkpoints;
- per-window predictions and component dumps;
- manuscript tables, figures, and generated paper files.

The MIT License covers only code and documentation created for this artifact.
It does not relicense third-party data or baseline software.

### External comparisons and secondary datasets

Adapted baseline implementations and outputs for MAGIC, ORTHRUS-1D-S,
ThreaTrace, and FLASH are not included. Complete prepared configurations and
artifacts for THEIA, CLEARSCOPE, and E5 are also not included.

Consequently, the repository supports the PORTENT CADETS experimental core.
It is not sufficient by itself to reproduce:

- the complete external-baseline comparison table;
- THEIA or CLEARSCOPE three-seed experiments;
- E5 analyses;
- cross-host transfer results;
- every paper figure or timing number.

## Reproducibility boundary

The following claims are supported by the artifact:

1. The implementation is inspectable and syntactically executable.
2. Core state, calibration, causal-window, graph-masking, cache, and
   evaluation behavior is covered by tests that do not require restricted
   data.
3. The CADETS branch definitions, split fractions, model settings, and seeds
   are explicit.
4. After authorized inputs are prepared in the declared schema, the CADETS
   branches can be trained and evaluated with the provided configs.
5. Predictions can be audited with paired cluster bootstrap, operating-point,
   visibility, and latency utilities.

The following claims are not made:

1. A clean checkout reproduces the manuscript without external data.
2. The included utilities automatically locate every manuscript table or
   figure.
3. Wall-clock results transfer across hardware or software versions.
4. External-baseline or cross-dataset results can be regenerated from this
   repository alone.

## Release integrity

A reproduction record should include the Git commit, clean-tree status,
command lines, seed, environment versions, hardware, and hashes of the
licensed input files. Input hashes are intentionally stored outside this
public repository when the hashes would reveal restricted-file metadata.

The release should not contain:

- access tokens, passwords, private keys, or credential-store files;
- absolute paths from a developer machine;
- raw or derived licensed records;
- checkpoints or prediction parquet files;
- compiled manuscript files.
