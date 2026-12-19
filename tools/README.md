# Analysis and Evaluation Utilities

The public artifact includes the utilities needed for data conversion,
calibration analysis, uncertainty estimation, causality auditing, timing,
and selected frozen-output attribution analyses.

Run module help from the repository root:

```bash
python tools/<group>/<module>.py --help
```

## `data/`

| Script | Purpose |
|---|---|
| `raw_to_edge_csv.py` | Stream supported CDM JSON chunks into compact edge CSV |
| `export_semantic_csv.py` | Export edge rows with additional CDM semantic columns |
| `export_node_semantics.py` | Build UUID-indexed entity semantics from CDM JSON or a tar member |
| `augment_processed_semantics.py` | Join event semantics from raw CDM to an aligned processed CSV |
| `normalize_edges.py` | Apply the documented edge-type normalization policy |
| `dedup_csv.py` | Remove complete business-field duplicates without editing the input in place |

## `eval/`

| Script | Purpose |
|---|---|
| `bootstrap_ci.py` | Paired entity-cluster bootstrap and confidence intervals |
| `calibration_variants.py` | Compare raw, one-sided, two-sided, and Fisher calibration |
| `aggregate_runs.py` | Aggregate seed-level metrics into mean/SD summaries |
| `e2e_queue_audit.py` | Combine scoring, profile, and ingestion records into queue latency |
| `adp_multistage.py` | Compute ADP over declared attack stages |

## `audit/`

| Script | Purpose |
|---|---|
| `online_visibility_audit.py` | Check target masking, prior-window accumulation, causal prefixes, and prefix replay |

## `bench/`

| Script | Purpose |
|---|---|
| `ingest_window_latency.py` | Measure source parsing and window construction without model scoring |

## `analysis/`

These scripts consume frozen model outputs or component tables:

- `summarize_sixway_ablation.py`;
- `behavior_state_attribution.py`;
- `prediction_branch_increment.py`;
- `review1_sc_branch_increment.py`;
- `staging_component_ablation.py`;
- `build_staging_transition_features.py`.

They implement the same-checkpoint six-branch, component-group, incremental
prediction-branch, and staging-transition analyses described in the
manuscript. Their required input artifacts are not distributed with the
repository; pass explicit paths and record the calibration partitions and
random seeds.

## Compatibility wrappers

`tools/aggregate_runs.py` and `tools/bootstrap_ci.py` preserve import paths
used by tests. Implementations live under `tools/eval/`.
