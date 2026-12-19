# PORTENT

Public research artifact for **PORTENT**, a causal, window-level anomaly
detection method for provenance-style security event logs.

The repository contains the model implementation, frozen CADETS E3
configurations, data-format converters, evaluation utilities, selected
attribution analyses, and tests. It is designed to make the method and its
controlled experiments inspectable and repeatable when the licensed input data
have been obtained separately.

## Artifact status

This is a code and model artifact, not a redistribution of the datasets or of
all manuscript results.

| Component | Availability in this repository |
|---|---|
| Model and training pipeline | Included |
| CADETS 4/06, 4/12, and 4/13 six-branch configurations | Included |
| Data conversion and semantic-export helpers | Included |
| Calibration, bootstrap, and operating-point utilities | Included |
| Unit and protocol tests | Included |
| Licensed CDM data and derived labels | Not included |
| Checkpoints, predictions, and manuscript tables | Not included |
| External baseline implementations and outputs | Not included |
| THEIA, CLEARSCOPE, and E5 prepared configurations | Not included |

The CADETS experiments can be rerun after the required inputs are prepared.
The repository alone cannot regenerate the complete paper, including external
baseline comparisons and cross-dataset analyses. See
[`docs/ARTIFACT.md`](docs/ARTIFACT.md) for the complete scope statement.

## Method overview

PORTENT scores entities in fixed chronological windows and separates the
current window from strictly earlier context.

1. The parser and windowizer construct provenance events and chronological
   windows without using future windows.
2. A causal sequence predictor models relation, counterpart-type, and timing
   errors. A masked-graph predictor scores behavior after removing a
   deterministically selected target group. A node-type classifier supplies
   the static reference branch.
3. The behavioral state combines prediction errors with current-window
   semantic statistics and causal cumulative statistics. The full state uses
   20 behavioral components and an availability mask.
4. Observed components are mapped through a benign-reference mid-rank ECDF.
   The two-sided tail probability is

   $$
   z_j(a)=\frac{n_j^{<}(a)+0.5n_j^{=}(a)+0.5}{|D_j|+1},
   \qquad
   q_j(a)=2\min\{z_j(a),1-z_j(a)\}.
   $$

   The full aggregate retains the configured denominator and distinguishes
   unavailable components from observed normal behavior through availability
   indicators.
5. Thresholds are selected on a separate benign partition. Labels are loaded
   only after scoring for final evaluation.

The controlled branches are `nodetype`, `seq`, `graph`, `seq_graph`,
`seq_graph_context`, and `full`. They are provided for three attack days and
can be run with seeds 17, 29, and 41.

The implementation retains the identifiers `flashrt`, `flashrt_rep`, and
`FLASHRT_DUMP_COMPONENT_SUPERSET` for compatibility with recorded
experiments. These are legacy code identifiers, not separate methods.

## Repository layout

```text
run.py
    training, benign calibration, inference, and evaluation
compute_adp.py
    ADP calculation from generated predictions

src/
    model, state, parser, window, cache, and evaluation implementation
configs/cadets_e3/
    day06/, day12/, and day13/ six-branch YAML configurations
tools/
    data/       input-format conversion and semantic export
    eval/       bootstrap, calibration, operating-point, and queue audits
    audit/      online-visibility checks
    bench/      parsing and window-construction latency
    analysis/   selected frozen-output attribution analyses
tests/
    unit, equivalence, streaming, and protocol tests
docs/
    artifact scope, input format, evaluation protocol, and reproduction guide
```

## Environment

The reference environment uses Python 3.11 with PyTorch and PyTorch Geometric.
Release verification was also performed with Python 3.12.6, PyTorch 2.11.0,
and PyTorch Geometric 2.8.0.

```bash
python -m venv .venv
# Activate the environment for the selected shell.
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

For the test suite, install `requirements-dev.txt`. A `torch-scatter` wheel
matching the selected PyTorch and CUDA versions may need to come from the
matching PyG wheel index. The dependencies use compatible minimum versions
rather than a platform-specific lock file. Record the exact Python, PyTorch,
CUDA, PyG, and `torch-scatter` versions with each reproduction.

An optional Conda environment specification is provided in
[`environment.yml`](environment.yml).

## Data

DARPA CDM data and derived labels are not distributed here. Obtain them from
the authorized source and comply with the applicable data-use terms.

Prepared YAML files read inputs from `data/raw/` and `data/processed/`.
Those directories are ignored by Git. The minimal processed edge CSV has the
columns:

```text
actorID, actor_type, objectID, object_type, action,
timestamp, exec, path
```

Prepared runs also require the semantic columns and label/stage JSON files
referenced by their YAML configuration. The converter in
`tools/data/raw_to_edge_csv.py`, the semantic exporters, and
`tools/data/dedup_csv.py` cover the release's supported preparation steps.
CDM archive revisions can differ, so verify generated filenames and columns
against the selected config. Detailed schemas and preparation constraints are
in [`docs/DATA_FORMAT.md`](docs/DATA_FORMAT.md).

## Running an experiment

After preparing the inputs referenced by the config, run one branch with:

```bash
python run.py \
  --config configs/cadets_e3/day06/full.yaml \
  --seed 17 \
  --no-epoch-probe \
  --output-dir outputs/cadets_e3/day06/full \
  --run-name seed17
```

Run the other branches by selecting the corresponding YAML file and output
path. Use seeds 17, 29, and 41 for the controlled three-seed comparison.
A run writes `metrics.json` and `predictions.parquet` below its output
directory.

The six-branch summary utility expects the directory convention shown above:

```bash
python tools/analysis/summarize_sixway_ablation.py \
  --run-root outputs/cadets_e3 \
  --out-prefix outputs/cadets_e3/analysis/sixway_ablation
```

See [`docs/REPRODUCING.md`](docs/REPRODUCING.md) for the complete command
convention and checks.

## Evaluation

The evaluation code reports node-window and entity-level ranking, precision,
recall, F1, ADP, operating points, detection delay, and paired
entity-cluster bootstrap intervals.

The evaluation protocol is specified in
[`docs/EVALUATION_PROTOCOL.md`](docs/EVALUATION_PROTOCOL.md). The modular
scripts under `tools/eval/` take explicit paths and do not recreate every
manuscript table automatically. External baseline outputs and their common-key
adapters are outside this public release.

## Tests

Focused state and calibration tests:

```bash
python -m pytest tests/test_variants.py tests/test_calibration_variants.py
```

Complete test collection:

```bash
python -m pytest
```

The tests do not require licensed datasets and cover parsing, chronological
windows, causal sequence behavior, masked graph equivalence, edge
aggregation, mid-rank ties, availability masks, fixed-denominator
aggregation, checkpointing, cache correctness, bootstrap statistics, and
queue-audit utilities.

## Documentation

- [`docs/ARTIFACT.md`](docs/ARTIFACT.md) — artifact inventory and scope
- [`docs/DATA_FORMAT.md`](docs/DATA_FORMAT.md) — input representation and data
  preparation
- [`docs/EVALUATION_PROTOCOL.md`](docs/EVALUATION_PROTOCOL.md) — causal,
  calibration, threshold, uncertainty, and operating-point definitions
- [`docs/REPRODUCING.md`](docs/REPRODUCING.md) — experiment commands and
  reproducibility checklist
- [`tools/README.md`](tools/README.md) — included analysis utilities

## License and data use

The code and documentation are released under the MIT License; see
[`LICENSE`](LICENSE). The license does not grant rights to DARPA CDM data,
derived labels, or third-party baseline implementations.

## Citation and contact

Citation metadata is provided in [`CITATION.cff`](CITATION.cff). Until an
archival paper record or DOI is available, cite the repository and exact
commit:

```text
caizhong-que. PORTENT. GitHub repository.
https://github.com/caizhong-que/PORTENT
```

Use the repository issue tracker for code and reproduction questions. Do not
post licensed data, credentials, checkpoints containing restricted data, or
machine-specific paths in an issue.
