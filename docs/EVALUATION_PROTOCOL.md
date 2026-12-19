# Evaluation Protocol

## Causality boundary

PORTENT scores a completed fixed-length window. A score may use:

- events in the current completed window; and
- state accumulated from strictly earlier windows.

It may not use later windows or labels. Cumulative component builders use
prior-window state. The causal sequence branch is scored from a causal
prefix, and the masked-graph branch removes the target group before
aggregation. `tools/audit/online_visibility_audit.py` checks these properties
at the code and executable levels.

Window-level scoring is not the same as event-by-event inference inside the
window. Performance or causality claims should state this boundary.

## Chronological benign partitions

The CADETS configs divide the benign period chronologically into partitions
used for different fitting and calibration operations. The exact fractions
are recorded under `data.splits` in each YAML file. The partitions include
representation training, model selection, component calibration, trend
training, residual reference, and score calibration.

No attack partition is used to:

- construct the vocabulary;
- fit normalization buckets or benign reference distributions;
- select component aggregation weights;
- choose the benign threshold.

## Component calibration

For component $j$, benign reference values are $D_j$. For value $a$, define

$$
n_j^{<}(a)=\sum_{x\in D_j}\mathbb{I}(x<a), \qquad
n_j^{=}(a)=\sum_{x\in D_j}\mathbb{I}(x=a).
$$

The empirical rank is

$$
z_j(a)=\frac{n_j^{<}(a)+0.5n_j^{=}(a)+0.5}{|D_j|+1}.
$$

The two-sided tail probability is

$$
q_j(a)=2\min\{z_j(a),1-z_j(a)\}.
$$

The mid-rank term prevents a value tied with the benign maximum from
automatically receiving zero tail probability. In a constant benign
reference, an observed equal value is neutral rather than maximally
anomalous.

The full aggregate uses the fixed configured component denominator and an
availability mask. Missing components are not treated as observed normal
values. `tools/eval/calibration_variants.py` provides the raw,
one-sided, two-sided, and Fisher comparison used on frozen component values.

## Threshold selection

For target benign tail rate $\eta$, the threshold is the
$(1-\eta)$-quantile of final scores in the benign score-calibration
partition:

$$
\theta=\operatorname{Quantile}_{1-\eta}(D_{\mathrm{score\_cal}}).
$$

Scores for the test period are computed and stored first. Labels are then
loaded to calculate ranking and threshold metrics. A result is not valid if
threshold selection used the test labels or test score distribution.

## Evaluation units

Report the unit with every result:

- **node-window**: one entity in one fixed window;
- **entity**: aggregation of a candidate entity's window scores over the
  evaluation span, with the chosen top-k rule stated;
- **attack stage**: detection of a malicious entity within a temporally
  intersecting ground-truth stage;
- **window or queue**: operational timing and backlog.

Entity aggregation, stage scope, and common-key filtering can change the
number of positives and the chance precision. They must not be mixed
silently.

## Metrics

Ranking metrics include AUROC and average precision. Operational metrics
include precision, recall, F1, and ADP at the benign-calibrated threshold or
at declared alert budgets. Detection delay is reported only with its origin
and scoring-window endpoint. Operational metrics should not be described as
comparable when their candidate sets or thresholds differ.

## Common-key comparisons

When two methods emit different node-window coverage, build the common
`(window, entity)` key intersection and report coverage before and after the
intersection. The common-key manifest is an external input to the evaluation
because adapted baseline outputs are not distributed in this repository.

A common-key result answers a ranking question on a shared subset. It does
not mean that two detectors had the same training data, feature coverage,
calibration sequence, or operational candidate set.

## Uncertainty

Paired bootstrap resamples entities as clusters so all windows from one
entity remain together. The default analysis uses 1,000 draws and percentile
95% confidence intervals. Report the number of clusters, bootstrap draws,
random seed, and whether the comparison is paired on the same instances.

Three training seeds characterize optimization variability. They do not
characterize variability across hosts, campaigns, or engagement days.

## System timing

Timing is reported in stages:

1. source parsing;
2. window construction;
3. model scoring;
4. complete queue latency.

A measured throughput must be accompanied by the timing scope, batch size,
device, model initialization handling, and input event rate. Wall-clock
numbers are hardware- and software-dependent and should be rerun on the
target system.
