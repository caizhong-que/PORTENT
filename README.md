# PORTENT

PORTENT is a research codebase for causal, window-level host-security anomaly
detection from provenance-style event logs. It provides the model, the frozen
six-branch experiment configurations, data-preparation utilities, evaluation
scripts, and tests used to study the model under a common temporal protocol.

This repository is a code and reproducibility release. It does not redistribute
DARPA CDM data, labels, trained checkpoints, prediction files, or manuscript
artifacts.

## Method overview

The pipeline processes an event stream in fixed chronological windows:

1. The parser and windowizer expose the current window and strictly earlier
   context.
2. Event and path features feed a causal sequence predictor, a masked-graph
   predictor, and a static node-type reference.
3. A behavioral state combines predictor errors with current-window semantic
   features and causal cumulative statistics.
4. Each component is calibrated against a benign reference partition using a
   mid-rank empirical CDF. The default aggregate uses the fixed component
   denominator (`J=20`) and an availability mask; missing components are not
   treated as observed anomalies.
5. A threshold is calibrated on a separate benign partition. Labels are loaded
   only for evaluation after scoring.

The source retains some internal names such as `flashrt`, `flashrt_rep`, and
`FLASHRT_DUMP_COMPONENT_SUPERSET` for compatibility with the recorded
experiments. Those identifiers are not alternate product names.

## Repository layout

```text
run.py                     training, calibration, inference, and evaluation
compute_adp.py             ADP aggregation from prediction files
src/
  data/                    event parser, vocabulary, and window construction
  models/                  sequence, graph, semantics, state, and calibration
  eval/                    protocol and metrics
  cache/                   optional layerwise cache implementation
configs/_review_p0/        CADETS 4/06, 4/12, and 4/13 six-branch configs
tools/
  data/                    CDM/edge CSV preparation and label helpers
  eval/                    paired bootstrap, operating points, and audits
  audit/                   visibility and feature-parity checks
  bench/                   ingestion and window-latency measurement
  analysis/                selected same-checkpoint attribution analyses
tests/                     unit and protocol tests
```

The six controlled branches are `nodetype`, `seq`, `graph`, `seq_graph`,
`seq_graph_context`, and `full`. Each is defined for seeds 17, 29, and 41.

## Environment

The reference environment uses Python 3.11 with PyTorch and PyTorch Geometric.
CPU runs are supported for smoke tests; full training uses CUDA when available.

```bash
python -m venv .venv
# Activate the environment for your shell.
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Install a `torch-scatter` build compatible with the selected PyTorch and CUDA
versions when using the full test suite. Some platforms require installing it
from a matching PyTorch/PyG wheel rather than building it from source.

Development and test dependencies are listed in `requirements-dev.txt`.

## Data

Public DARPA CADETS/CDM files and derived labels are not included. Place
licensed data under `data/raw/` and prepared files under `data/processed/`;
both directories are ignored by Git.

The main pipeline consumes gzip-compressed edge CSVs with these required
columns:

```text
actorID, actor_type, objectID, object_type, action,
timestamp, exec, path
```

Prepared configs may also reference semantic columns derived from CDM node
tables and JSON label/stage files. The paths expected by a run are explicit in
its YAML configuration. The scripts under `tools/data/` cover compact edge-CSV
conversion, duplicate removal, normalization, semantic augmentation, and stage
construction. Because source archives differ by release, verify that the
generated filenames match the selected configuration before launching a run.

## Running

The configs under `configs/_review_p0/` are self-contained experiment
definitions. After preparing the files referenced in a config, run one branch
with:

```bash
python run.py \
  --config configs/_review_p0/cadets_06_full.yaml \
  --seed 17 \
  --no-epoch-probe \
  --output-dir outputs/runs/day06/full
```

Use the corresponding filename and output directory for the other branches.
To check the command-line options:

```bash
python run.py --help
```

Experiment outputs are written below `outputs/` and are intentionally ignored.
The large tables, predictions, checkpoints, and timing records from the paper
are external artifacts and are not required to run the code.

## Evaluation protocol

The evaluation scripts use a shared `(window, entity)` key when comparing
methods. They report node-window and entity-level ranking, precision, recall,
F1, and paired confidence intervals computed by resampling entities as
clusters. Thresholds are selected from benign calibration partitions, never
from attack labels.

The controlled branch definitions and split sizes live in the YAML files. In
the main configurations, the optional forecaster is disabled by the frozen
fixed weighting configuration; it should not be interpreted as part of the
main six-branch score. Code comments and legacy identifiers may retain earlier
experimental terminology.

For reproducibility, record the commit, configuration, seed, Python/PyTorch
versions, and input-file hashes with every run.

## Tests

```bash
python -m pytest tests/test_variants.py tests/test_calibration_variants.py
python -m pytest
```

The focused tests cover the state construction, mid-rank tie handling,
availability masks, fixed-denominator Fisher aggregation, and calibration
variants. The complete suite additionally exercises parsing, graph masking,
streaming, cache correctness, and evaluation utilities.

## Artifacts and security

The repository ignore rules exclude raw and processed data, run outputs,
logs, checkpoints, parquet/pickle-like model artifacts, PDFs, and local
environment files. Do not commit credentials or machine-specific absolute
paths. Use relative paths in configs and scripts.

## License

This project is released under the MIT License. See `LICENSE`.

## Citation

No archival DOI or final citation record is bundled with this release. Until a
paper record is available, cite the repository URL together with the exact
commit used.
