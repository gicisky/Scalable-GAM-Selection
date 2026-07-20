# Recent direct-baseline and operator-boundary extension

Date locked: 2026-07-19

This extension is supplementary evidence. It does not replace the 15-dataset
main experiment and must not be merged into the main-table averages.

The interrupted file `results/formal_shared_run0_locked.jsonl` is superseded
because its records predate the locked outer-evaluation timing and source-hash
fields. No row from that file is eligible for final analysis. Formal run 0 is
restarted in full in `results/formal_shared_run0_locked_v2.jsonl`.

## Datasets

The pre-registered direct-baseline set contains five binary HDLSS datasets:

- colon
- DLBCL
- Leukemia
- Arcene
- Prostate

Before each run, the loader verifies and records the number of classes and class
counts; labels must not be silently merged. A raw no-header audit confirms two
classes in colon, DLBCL, Leukemia, Arcene, and Prostate. The local Leukemia1 and
CrohnDisease files are multi-class and are excluded from this protocol. The new
runner reads the matrices with `header=None` and records the sample count,
avoiding the first-row loss in the legacy project CSV helper.

## Leakage control shared by all protocols

1. Use the same stratified outer folds and random seeds.
2. Fit min-max scaling on the outer-training fold only.
3. Construct any candidate pool on the outer-training fold only.
4. Never use the outer-test labels for feature ranking, parameter selection, or
   stopping.
5. Evaluate every returned subset with the same 5-NN Manhattan classifier.
6. Report accuracy, macro-F1, balanced accuracy, selected-feature count,
   selector wall time, prescreening time, and peak resident memory separately.

Seeds are `42 + 17 * run_id` for the outer split and
`42 + 1000 * run_id + 37 * fold + method_offset` for a selector. The formal
extension uses three runs and five outer folds. Pilot runs use one run and one
explicit outer fold, but never use test performance to tune hyperparameters.

## Protocol A: MEL-Native

- Preserve the official real-valued multi-task PSO encoding, two subpopulations,
  native variable-length thresholding, native fitness
  `0.9 * CV_error + 0.1 * selected_fraction`, population size 20, 100
  iterations, threshold 0.6, and 3-NN fitness classifier.
- Apply MEL to the fold-safe scaled outer-training feature matrix without the
  shared 1000-feature prescreen. This keeps the native search space.
- Use MEL's native returned subset. Do not relabel a post-hoc top-k subset as MEL.
- Report it in a separate native-wrapper table. Its accuracy may be discussed
  alongside other methods, but its feature-count and search-space differences
  must be visible.

## Protocol B/C: shared-pool fixed-K comparison

- On each outer-training fold, create one shared fold-safe 1000-feature pool
  using the existing HMRF prescreen (`0.5 * normalized MI + 0.5 * normalized
  ReliefF`). Store the original feature indices and a hash of the pool.
- Give exactly this same pool, in the same order, to every method below.
- Requested features: K = 20.

| Method | Pool | K | Role |
|---|---:|---:|---|
| Dense-GAM | 1000 | 20 | representation-aware graph-guided wrapper |
| GRACES | 1000 | 20 | recent learned sample-graph selector |
| MI | 1000 | 20 | relevance filter control |
| mRMR | 1000 | 20 | relevance-redundancy filter control |
| ReliefF | 1000 | 20 | neighborhood filter control |

GRACES uses the authors' implementation and real-data defaults: hidden sizes
64/32, learning rate 0.001, graph quantile 0.95, ten dropout copies, zero
Gaussian noise, and K=20. Dropout probability and F-correction are fixed before
the run; they are not selected with outer-test results.

The manuscript must describe the pool as **shared fold-safe prescreening**, not
as a native GRACES restriction:

> The candidate-pool restriction was introduced solely for the recent-baseline
> comparison protocol. It equalizes the searchable feature space across methods
> and evaluates downstream selectors under the same fold-safe candidate budget.

## Pilot gate

Run colon, Arcene, and Prostate first. The gate concerns feasibility and
software correctness only:

- all returned indices are unique and inside the shared pool;
- no outer-test information is accessed during selection;
- every output row contains the pool hash and software version;
- if one GRACES fold exceeds 30 minutes at the locked settings, stop the pilot
  and report the computational boundary. Do not reduce K or epochs after seeing
  accuracy.

## Pure operator-scale boundary

Use synthetic standardized matrices with fixed sample count and controlled
feature count `p in {500, 1000, 2000, 5000, 10000}`. An optional p=20000 point
is run only if the pre-run dense-memory estimate passes the configured safety
limit.

For candidate-wise dense, batched dense, exact-pruned sparse, and LSH paths,
report separately:

- graph construction time;
- fixed-query scoring time and queries/s;
- graph storage bytes (array payload, not Python object estimates);
- decision agreement against exact dense;
- maximum absolute score discrepancy against exact dense;
- edge count/density for sparse representations.

The redundancy penalty is averaged over the fixed selected context, matching
the operator used by the main Scalable-GAM runner. The earlier audit file
`operator_boundary_20260719.jsonl` used a summed penalty and is superseded; it
must not be cited or copied into submission materials.

Use float32 storage, fixed contexts/candidate queries, warm-up calls, five timing
repeats, and single-thread BLAS settings. This experiment measures the graph
operator only; it does not include GA updates or classifier fitting.

## Statistical reporting

For five datasets, emphasize fold-level distributions, dataset-level means,
wins/ties/losses, paired mean differences, bootstrap confidence intervals, and
effect sizes. Wilcoxon tests are exploratory at this sample size and must not be
used to claim universal superiority.
