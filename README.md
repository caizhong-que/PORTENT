# PORTENT

Research artifact for causal, window-level anomaly detection on
provenance-style event logs.

This repository accompanies the PORTENT manuscript. It contains the model
implementation, controlled experiment configurations, data-preparation
helpers, evaluation utilities, attribution analyses, and unit tests. The
repository is intended to make the experimental procedure inspectable and to
support reproduction of the reported CADETS E3 experiments when the required
licensed data have been obtained separately.

## Artifact scope

### Included

- the end-to-end `run.py` pipeline for training, benign calibration,
  inference, and evaluation;
- the parser, chronological windowizer, vocabulary builder, sequence
  predictor, masked-graph predictor, semantic and cumulative state, and
  benign calibration code under `src/`;
- frozen six-branch configurations for CADETS 4/06, 4/12, and 4/13 under
  `configs/_review_p0/`;
- scripts for paired cluster bootstrap, operating-point analysis, calibration
  variants, visibility checks, feature-parity checks, and latency
  measurement under `tools/`;
- selected same-checkpoint attribution and incremental-branch analyses under
  `tools/analysis/`;
- unit and protocol tests under `tests/`.

### Not included

The following items are not redistributed in this repository:

- DARPA CDM source data, derived edge CSVs, entity tables, labels, and attack
  stage files;
- trained checkpoints and generated prediction files;
- manuscript source files, figures, and compiled PDFs;
- implementations and adapted outputs of external baselines;
- complete configurations and prepared inputs for THEIA, CLEARSCOPE, and E5.

The excluded data contain licensed material or are too large for source
control. External baselines and additional datasets are not represented as
part of the self-contained artifact in this release.

### Reproducibility status

| Target | Status |
|---|---|
| Unit-level behavior of the state, calibration, parser, and evaluation code | Reproducible from the repository |
| CADETS 4/06, 4/12, and 4/13 controlled branches | Conditional on obtaining the licensed data and preparing the paths specified by each YAML file |
| Manuscript tables and figures | Requires experiment outputs plus the evaluation and aggregation choices for each reported table; the large paper artifacts are not included |
| External baselines and THEIA/CLEARSCOPE/E5 results | Not reproducible from this repository alone |
| Wall-clock latency and throughput | Hardware- and environment-dependent; rerun on the target system |

Accordingly, this release should be described as a code and model artifact
with a reproducible CADETS experimental core, not as a single-command
reproduction package for every result in the manuscript.

## Method summary

PORTENT scores entities in fixed chronological windows while distinguishing
the current window from strictly earlier context.

1. The data layer constructs host/entity provenance events and windows
   without using future windows.
2. A causal sequence predictor models relation, counterpart type, and timing
   errors. A masked-graph predictor models error after removing a
   deterministically selected target group. A node-type classifier provides
   the static reference branch.
3. The behavioral state combines prediction errors with current-window
   semantic statistics and causal cumulative statistics. The full-state
   configuration contains 20 behavioral components and an availability mask.
4. Each observed component is mapped through a benign-reference mid-rank
   empirical CDF. For component value \(a\), benign reference values \(D_j\),
   \(n_j^{<}(a)=\sum_{x\in D_j}\mathbb{I}(x<a)\), and
   \(n_j^{=}(a)=\sum_{x\in D_j}\mathbb{I}(x=a)\),

   \[
   z_j(a)=\frac{n_j^{<}(a)+0.5n_j^{=}(a)+0.5}{|D_j|+1}.
   \]

   Mid-rank handling prevents a tied maximum in the benign reference from
   receiving an unbounded maximum anomaly score.
5. The two-sided tail probability is
   \(q_j=2\min(z_j,1-z_j)\). The fixed-denominator aggregate retains the
   configured component count and uses availability indicators to distinguish
   missing components from observed normal values.
6. Thresholds are selected on a separate benign calibration partition.
   Evaluation labels are loaded only after scoring.

The six controlled branches used by the revision experiments are `nodetype`,
`seq`, `graph`, `seq_graph`, `seq_graph_context`, and `full`. Configurations
exist for the three CADETS attack days. Seeds 17, 29, and 41 can be selected
through `--seed`.

Some implementation identifiers, including `flashrt`, `flashrt_rep`, and
`FLASHRT_DUMP_COMPONENT_SUPERSET`, are retained for compatibility with the
recorded experiments. They do not denote a separate method or artifact.

## Repository structure

```text
run.py
    training, benign calibration, inference, and evaluation pipeline
compute_adp.py
    ADP aggregation from generated prediction records

src/data/
    event parser, vocabulary, and chronological window construction
src/models/
    sequence, masked graph, node type, semantic state, and aggregators
src/eval/
    evaluation interfaces and metrics
src/cache/
    optional layerwise cache implementation used in cache audits

configs/_review_p0/
    CADETS 4/06, 4/12, and 4/13 configurations for the six branches

tools/data/
    CDM/edge-CSV conversion, deduplication, normalization, and label helpers
tools/eval/
    bootstrap, operating points, calibration variants, and report utilities
tools/audit/
    online-visibility and baseline-feature parity checks
tools/bench/
    ingestion and window-construction latency measurement
tools/analysis/
    selected frozen-output attribution and incremental-branch analyses

tests/
    unit, equivalence, streaming, and protocol tests
```

## Environment

The implementation requires Python, PyTorch, and PyTorch Geometric. The main
environment used during development was Python 3.11; release verification was
also performed with Python 3.12.6, PyTorch 2.11.0, and PyTorch Geometric 2.8.0.
Full training uses CUDA when available, while CPU execution is supported for
small verification runs.

Create an isolated environment and install the declared dependencies:

```bash
python -m venv .venv
# Activate the environment for the selected shell.
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

`requirements.txt` specifies minimum compatible versions rather than a fully
locked environment. The full test suite also imports `torch-scatter`; install
a wheel matching the selected PyTorch and CUDA versions. The file
`requirements-dev.txt` records the test dependency.

For exact reproduction, log the operating system, Python version, PyTorch and
CUDA versions, PyG/torch-scatter builds, device, seed, commit, and input-file
hashes.

## Data

### Data availability

DARPA CDM data and derived labels are third-party licensed materials and are
not covered by this repository's MIT license. Users must obtain the original
files from the authorized distributor and comply with the applicable data-use
terms. Do not upload raw CDM records, labels, or derived tables containing
licensed event data to this repository.

The pipeline expects prepared inputs under `data/raw/` and
`data/processed/`. Both directories are ignored by Git. Each YAML file
declares the exact benign, attack, label, and stage paths used by that run.

### Input representation

The minimal compact edge-CSV representation consumed by the pipeline has the
following columns:

```text
actorID, actor_type, objectID, object_type, action,
timestamp, exec, path
```

Prepared configurations may require additional semantic columns exported from
CDM node tables. Label and attack-stage files are JSON records in the format
expected by `src/data/parser.py` and `run.py`.

The scripts in `tools/data/` provide conversion and augmentation operations
for the supported input formats. Because CDM archive revisions can differ in
file names and schema details, the preparation step is not a single
distribution-independent command. Before running an experiment, verify that
the generated paths and columns match the selected YAML configuration. The
repository does not include a checksum manifest for the restricted data.

## Running the CADETS experiments

After obtaining the licensed data and preparing the files referenced by a
configuration, run one branch with:

```bash
python run.py \
  --config configs/_review_p0/cadets_06_full.yaml \
  --seed 17 \
  --no-epoch-probe \
  --output-dir outputs/runs/day06/full
```

Use the corresponding configuration and output directory for other branches
and dates. For example:

```bash
python run.py \
  --config configs/_review_p0/cadets_12_seq_graph.yaml \
  --seed 29 \
  --no-epoch-probe \
  --output-dir outputs/runs/day12/seq_graph
```

The pipeline writes run-specific metrics and prediction records below the
selected output directory. Consult `python run.py --help` for component
dumps, benign-evidence exports, profile output, cache policies, and
evaluation-only options.

Generated files below `outputs/`, checkpoints, parquet files, logs, and local
data are ignored by Git.

## Evaluation protocol

The evaluation utilities support:

- node-window and entity-level ranking metrics;
- precision, recall, F1, and operating points at benign-calibrated or fixed
  alert budgets;
- paired entity-cluster bootstrap confidence intervals;
- common-key construction when comparing methods with different coverage;
- top-k delay, online efficiency, and end-to-end queue audits.

The main CADETS configurations use many benign partitions, including
representation training, model selection, component calibration, trend
training, residual reference, and score calibration. Attack labels are kept
outside fitting and threshold-selection operations and are used for final
evaluation. The exact split fractions are recorded in the YAML configs.

The optional forecaster is present in the implementation for controlled
analyses, but the main revision configurations use a fixed weighting
configuration (`alpha = 1.0`). Results from the optional forecaster should not
be conflated with the main fixed configuration.

The scripts under `tools/eval/` take explicit input paths and generally expose
their arguments with `--help`. They are modular utilities, not a single
preconfigured paper-table generator. The selection of a script, its input
manifest, and its output location must be recorded for each reported number.

## Tests

Run the focused state and calibration checks:

```bash
python -m pytest tests/test_variants.py tests/test_calibration_variants.py
```

Run the complete test collection:

```bash
python -m pytest
```

The tests cover chronological parsing and windows, sequence causality, masked
graph behavior and equivalence, edge aggregation, mid-rank calibration,
availability masking, fixed-denominator aggregation, checkpointing, cache
correctness, bootstrap analysis, and queue-audit utilities. Tests do not
require the licensed datasets.

## Reproducibility checklist

When reporting a reproduction attempt, record:

1. the repository commit and a clean-tree status;
2. the configuration path, random seed, and command line;
3. the source data release and SHA-256 hashes of every prepared input;
4. the environment and hardware details listed above;
5. the benign partition and threshold-selection procedure;
6. the evaluation script, common-key manifest, and bootstrap seed;
7. whether the result is node-window, entity, operating-point, delay, or
   system-latency evidence.

The current repository does not contain an end-to-end script that performs
data acquisition, CDM-to-CSV conversion, semantic augmentation, label
construction, all six branches, common-key evaluation, and table generation
without user-provided inputs and evaluation choices. Any claim of full
manuscript reproduction should therefore state which external assets and
steps were supplied outside this repository.

## Licensing

The source code in this repository is released under the MIT License. See
`LICENSE`.

The MIT License applies only to the code and documentation in this
repository. It does not grant rights to DARPA CDM data, derived labels, or
third-party baseline implementations, which remain subject to their own
terms.

## Citation and contact

No archival DOI is bundled with this release. Until a final paper record is
available, cite the repository together with the exact commit:

```text
caizhong-que. PORTENT. GitHub repository.
https://github.com/caizhong-que/PORTENT
```

Use the repository issue tracker for questions about code, configuration, and
reproduction. Do not include licensed data records, labels, credentials, or
machine-specific absolute paths in an issue or commit.
