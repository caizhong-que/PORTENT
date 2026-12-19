# Input Data Format

## Availability and licensing

The source and derived datasets used by the manuscript are not redistributed
with PORTENT. Users must obtain the DARPA CDM data from an authorized source
and follow its terms. Synthetic fixtures used by the tests are generated
inside the test process and contain no restricted records.

## Pipeline inputs

A configured run references up to four inputs:

1. a benign edge-table source;
2. an attack/test edge-table source;
3. an entity-window label file;
4. an attack-stage file.

The paths are declared in the `data` section of each YAML configuration.
Generated data are normally placed below `data/processed/`, which is ignored
by Git.

## Compact edge CSV

The streaming `EdgeCsvParser` accepts an uncompressed or gzip-compressed CSV.
Rows are interpreted as columns in the following order:

```text
actorID, actor_type, objectID, object_type, action,
timestamp, exec, path
```

Field meaning:

| Field | Meaning |
|---|---|
| `actorID` | Source entity UUID |
| `actor_type` | Source entity type |
| `objectID` | Destination entity UUID |
| `object_type` | Destination entity type |
| `action` | Audit event type |
| `timestamp` | Event time in seconds; raw CDM nanoseconds are converted during export |
| `exec` | Executable or subject-path attribute |
| `path` | Object/path attribute retained by the compact exporter |

Missing source or destination identifiers are skipped during parsing. Event
ordering and timestamps determine window membership. Do not claim a
reproduction if a converter reorders equal-timestamp records differently from
the recorded pipeline without auditing the effect.

The exporter in `tools/data/raw_to_edge_csv.py` converts CDM JSON records into
this representation. `tools/data/normalize_edges.py` provides an optional
edge-type normalization policy, and `tools/data/dedup_csv.py` removes rows
that are completely identical in business fields.

## Semantic extension

Paths, parent-process identifiers, command lines, and return attributes may
not be present in an eight-column edge CSV. The scripts under `tools/data/`
can append semantic columns from raw CDM records or UUID-indexed node tables.
Exact column availability depends on the source archive and conversion
route.

The behavioral state uses an availability mask. A semantic column that is
absent from a dataset is therefore represented as unavailable rather than as
an observed zero. Reproduction requires recording which semantic export path
was used.

## Labels

The `label_path` JSON maps scored `(window, entity)` keys to binary attack
membership. Labels are not read by source parsers or feature builders. They
are loaded only after scoring for final evaluation.

Label mapping and candidate selection must use the same host Uppercase/UUID
normalization and window index convention as the predictions. A mismatch in
timezone, window origin, stage scope, or UUID case produces a different
evaluation set even when the JSON is syntactically valid.

## Attack stages

The optional `attack_stages_path` JSON records attack intervals used to
compute stage recall and detection delay. Each test stream should be
evaluated only against stages intersecting its temporal scope. Delays are
computed from the first relevant attack event to the end of the first
scoring window whose entity prediction crosses the benign-calibrated
threshold.

## Deterministic preparation checks

Before training, verify:

1. the file paths and compressed extensions match the YAML config;
2. the CSV header matches the exporter used;
3. timestamps are monotone within each host stream;
4. complete-duplicate removal, when enabled, is applied consistently to
   benign and test inputs;
5. semantic columns and their missing-value representation match;
6. labels and stages use the same host/entity/window convention as
   predictions;
7. input hashes, row counts, and entity counts are logged.

The repository deliberately does not ship a universal raw-archive
preparation script because archive revisions may differ in filenames,
Avro/JSON wrappers, and node-table schemas. A preparation route must be
verified against the selected release rather than assumed to be equivalent.
