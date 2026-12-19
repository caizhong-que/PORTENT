# Reproduction Guide

## 1. Obtain the artifact

Use a fixed commit and verify that the working tree is clean:

```bash
git clone https://github.com/caizhong-que/PORTENT.git
cd PORTENT
git checkout <commit>
git status
```

Record the commit in the experiment log.

## 2. Create the environment

```bash
python -m venv .venv
# Activate the environment for the selected shell.
python -m pip install --upgrade pip
python -m pip install -r requirements-dev.txt
```

For training without the test extras, `requirements.txt` is sufficient.
Install a `torch-scatter` wheel compatible with the selected PyTorch and CUDA
build. Record operating-system, Python, PyTorch, CUDA, PyG, and
`torch-scatter` versions.

An optional Conda specification is available:

```bash
conda env create -f environment.yml
```

## 3. Verify the code without licensed data

```bash
python -m pytest tests/test_variants.py tests/test_calibration_variants.py
python -m pytest
```

The focused tests cover the behavioral state, availability mask, mid-rank
tie behavior, and calibration variants. The complete suite also covers
parsing, windows, graph masking, streaming, cache correctness, bootstrap
statistics, and protocol utilities.

These tests establish software behavior; they cannot validate a reproduction
of restricted-data results.

## 4. Prepare licensed inputs

Obtain the DARPA data from the authorized distributor. Place generated files
below `data/processed/` according to the paths in the selected YAML config.

`tools/data/raw_to_edge_csv.py` converts supported CDM JSON chunks to compact
edge CSVs. The semantic exporters append attributes recovered from CDM
events or UUID-indexed node tables. `tools/data/dedup_csv.py` removes exact
duplicate rows when that policy belongs to the reproduction protocol.

Before training, verify:

- required CSV columns and timestamp units;
- complete-duplicate policy;
- semantic-column availability;
- entity UUID and host normalization;
- label JSON and attack-stage time scope;
- row counts and SHA-256 hashes of the prepared inputs.

See [`DATA_FORMAT.md`](DATA_FORMAT.md).

## 5. Run the six controlled branches

One branch can be executed with:

```bash
python run.py \
  --config configs/cadets_e3/day06/full.yaml \
  --seed 17 \
  --no-epoch-probe \
  --output-dir outputs/cadets_e3/day06/full \
  --run-name seed17
```

Repeat for:

- days `day06`, `day12`, and `day13`;
- branches `nodetype`, `seq`, `graph`, `seq_graph`,
  `seq_graph_context`, and `full`;
- seeds `17`, `29`, and `41`.

The resulting convention is:

```text
outputs/cadets_e3/<day>/<branch>/seed<seed>/metrics.json
outputs/cadets_e3/<day>/<branch>/seed<seed>/predictions.parquet
```

## 6. Summarize the controlled comparison

```bash
python tools/analysis/summarize_sixway_ablation.py \
  --run-root outputs/cadets_e3 \
  --out-prefix outputs/cadets_e3/analysis/sixway_ablation
```

This produces seed detail, mean/SD summaries, and paired deltas relative to
the declared reference branch. Inspect positive counts and coverage before
interpreting a metric.

## 7. Run evaluation and audit utilities

Available evaluation functions include:

- `tools/eval/bootstrap_ci.py`: paired entity-cluster bootstrap;
- `tools/eval/calibration_variants.py`: raw and calibrated alternatives;
- `tools/eval/e2e_queue_audit.py`: score, profile, and ingestion timing;
- `tools/eval/adp_multistage.py`: ADP over declared attack stages;
- `tools/audit/online_visibility_audit.py`: causality checks;
- `tools/bench/ingest_window_latency.py`: parsing/window timing.

Use `--help` or the module documentation for explicit arguments. Record the
selected inputs, output paths, random seeds, thresholds, and key manifests.

## 8. Reproducibility record

Include the following in a reproduction report:

1. repository commit and clean-tree status;
2. exact command line and YAML configuration;
3. training and bootstrap seeds;
4. operating-system, Python, PyTorch, CUDA, PyG, and extension versions;
5. GPU/CPU model and memory;
6. licensed source release and prepared-input hashes;
7. semantic export and duplicate-removal policy;
8. benign partitions used for fitting and calibration;
9. node-window/entity/stage units and positive counts;
10. threshold-selection and common-key rules;
11. random seed and number of bootstrap draws;
12. timing scope and hardware for latency measurements.

## Scope of an independent reproduction

A CADETS comparison can be considered a reproduction of the artifact when
the six branches, three days, seeds, split protocol, calibration reference,
metrics, and uncertainty analysis follow these definitions.

The current public artifact does not provide complete inputs or adapters for
external baselines, THEIA, CLEARSCOPE, E5, or cross-host transfer. Results
from those analyses require materials outside this repository and should be
identified as externally supplied rather than as reproduced from this
release alone.
