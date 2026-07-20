# Scalable-GAM

> **Representation-Aware Computational Reformulation for Scalable Graph-Guided Wrapper Feature Selection**

![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)
![Python](https://img.shields.io/badge/Python-3.10+-blue)
![Status](https://img.shields.io/badge/Status-Submitted-lightgrey)
![Domain](https://img.shields.io/badge/Domain-Feature%20Selection-orange)

---

## Framework Overview

<p align="center">
  <img src="figures/Graphical_Abstract_AUTHOR_REVIEW_REQUIRED_01.png" width="950" alt="Representation-aware Scalable-GAM operator">
</p>

<p align="center">
  <em>A unified graph-guided scoring abstraction with exact dense, pruned sparse, approximate LSH, and finite-budget execution paths.</em>
</p>

---

## Introduction

**Scalable-GAM** (**Scalable Graph-Augmented Metaheuristic feature selection**) is a representation-aware framework for graph-guided wrapper feature selection in high-dimensional classification.

Graph-guided wrappers can exploit feature relationships while receiving direct feedback from a downstream classifier, but repeated candidate-wise access to a dense feature graph creates substantial runtime and memory pressure. Scalable-GAM addresses this computational bottleneck by separating three concepts that are often conflated:

- the mathematical objective: **graph-guided scoring**;
- the data structure: **graph representation**;
- the computational path: **execution strategy**.

The same graph-guided decision abstraction is instantiated as **Exact-GAM**, **Dense-GAM**, **Sparse-GAM**, **LSH-GAM**, and **Full-GAM**. Dense-GAM preserves the exact dense score while evaluating candidates in a batch. Sparse-GAM prunes graph storage, LSH-GAM approximates candidate-pair construction, and Full-GAM adds finite-budget stopping. These paths address different deployment constraints and are not presented as interchangeable speedup techniques.

This repository accompanies the submitted EAAI manuscript:

> *Scalable Graph-Guided Wrapper Feature Selection through Representation-Aware Computational Reformulation*

Repository: [public repository withheld during double-anonymized review]

---

## Key Innovations

1. **Representation-aware graph operator**  
   Scalable-GAM formulates candidate evaluation as a common graph operator and decouples graph-guided scoring from graph representation and execution strategy.

2. **Exact dense batch equivalence**  
   Dense-GAM replaces candidate-wise dense graph access with batched numerical evaluation while preserving the same candidate scores and decisions. The manuscript establishes dense-score equivalence and search-trajectory inheritance under matched initialization, randomness, tie-breaking, and optimizer updates.

3. **Unified execution framework**  
   Exact dense, batched dense, top-r sparse, LSH approximate, and finite-budget paths share the same graph-evaluation interface instead of being implemented as unrelated algorithms.

4. **Mechanism-level experimental attribution**  
   Full-search diagnostics, a fixed-query replay, a dense/sparse-by-stop/no-stop factorial design, and candidate-pool scaling separate execution gains from representation changes, approximation effects, and finite-budget search.

5. **Operating-regime rather than universal-dominance analysis**  
   The framework identifies when exact fidelity, sparse storage, approximate construction, early stopping, fast filters, or stable embedded selectors are preferable under different runtime, memory, accuracy, and stability constraints.

6. **Broad reproducible validation**  
   Evaluation covers 15 public high-dimensional stress-test datasets, three industrial engineering datasets, five-fold nested validation, ten-run internal fidelity analysis, strong filter/embedded/ensemble baselines, stability, scalability, and parameter sensitivity.

---

## Highlights

- **A representation-aware graph operator decouples graph-guided scoring from graph representation and execution.**
- **Dense, sparse, and LSH paths share a unified graph-evaluation framework.**
- **Dense-GAM preserves classification accuracy while achieving approximately 30× faster graph evaluation in fixed-query replay.**
- **Controlled ablations separate representation gains from finite-budget search.**
- **Validation on 15 high-dimensional benchmarks and three industrial datasets demonstrates engineering applicability.**
- **All supervised preprocessing, relevance estimation, candidate pooling, and graph construction are rebuilt inside each outer-training fold.**

---

## Main Results Preview

### Internal graph-guided comparison

| Method | Macro accuracy | Average rank | Time/fold (s) | Speedup vs Exact-GAM | Peak memory (MB) |
|---|---:|---:|---:|---:|---:|
| Exact-GAM | 0.8466 | 3.23 | 651.53 | 1.00× | 15.60 |
| **Dense-GAM** | **0.8463** | **3.03** | **40.38** | **16.13×** | 8.11 |
| Sparse-GAM | 0.8394 | 4.27 | 75.97 | 8.58× | 6.52 |
| LSH-GAM | 0.8389 | 4.87 | 74.37 | 8.76× | **2.74** |

Dense-GAM is statistically indistinguishable from Exact-GAM in dataset-level accuracy (`Wilcoxon p = 0.683`) while substantially reducing mean fold time.

### Fixed-query operator replay

| Dataset | Paired speedup | Candidate agreement |
|---|---:|---:|
| Arcene | 29.98 ± 0.73× | 100% |
| Ovarian | 30.52 ± 0.76× | 100% |
| CrohnDisease | 30.08 ± 0.42× | 100% |

The replay fixes the fold-specific dense graph, top-1000 candidate pool, 600-query sequence per fold, 400-candidate sets, 10-feature contexts, redundancy weight, and random seeds. Optimizer updates, classifier fitting, graph construction, and early stopping are outside the timed region.

The complete diagnostic release additionally provides all 9,000 per-query discrepancy and agreement records, 75 retained paired timing records, and a separate candidate-count scaling grid over 50, 100, 200, 400, and 800 candidates. Across all replay queries, candidate decisions agree in 9,000/9,000 cases and the maximum absolute score discrepancy is `1.430511474609375e-06`. The retained paired timings yield a mean speedup of 30.19× (range: 28.41×–31.74×).

Reproduce the extended diagnostic and its supplementary figures with:

```bash
python experiments/09_run_fixed_query_diagnostics_complete.py
python analysis/10_plot_fixed_query_diagnostics.py
```

The corresponding source data are in `results/diagnostics/P3_fixed_query_per_query.csv`, `P3_fixed_query_paired_timing.csv`, and `P3_candidate_count_scaling.csv`; Figures S4–S6 are retained under `figures/supplement/`.

### Engineering validation preview

| Dataset | Main engineering condition | Principal observation |
|---|---|---|
| SECOM | Imbalanced semiconductor monitoring | Sparse/Full-GAM provide the strongest tested balanced-accuracy regime; sparse storage is 85.9% lower than dense storage. |
| Steel Plates | Seven-class surface-defect inspection | The graph-guided paths remain competitive; dense storage is already small, so the practical storage gain is limited. |
| Gas Sensor Drift | Batch-aware distribution shift | Sparse/Full-GAM remain in the leading range, while Random Forest has the highest mean balanced accuracy. |

These outcomes support conditional engineering transfer, not universal superiority.

---


## 2026 Recent Direct-Baseline Extension

The audited extension adds two direct competitors without changing the main 15-dataset protocol:

- **Shared fixed-K protocol:** Dense-GAM, GRACES, MI, mRMR, and ReliefF on colon, DLBCL, Leukemia, Arcene, and Prostate; three runs × five outer folds; one fold-safe `p=1000` candidate pool; `K=20`; common 5-NN evaluation; 375/375 successful records.
- **MEL-Native:** official variable-length, full-space MEL protocol on the same five datasets; three runs × five folds; 75/75 successful records; reported separately from the fixed-K ranking.
- **Pure operator boundary:** dense loop, dense batch, exact sparse top-r, and LSH paths over `p={500,1000,2000,5000,10000}` with storage, throughput, agreement, and score-error logging.

Macro results under the shared protocol are:

| Method | Accuracy | Macro-F1 | BAcc | Selector time (s) |
|---|---:|---:|---:|---:|
| **Dense-GAM** | **0.8803** | **0.8672** | **0.8689** | 1.0991 |
| GRACES | 0.8184 | 0.7949 | 0.7955 | 4.0009 |
| MI | 0.8647 | 0.8516 | 0.8582 | 0.0003 |
| mRMR | 0.8777 | 0.8634 | 0.8666 | 0.0030 |
| ReliefF | 0.8697 | 0.8529 | 0.8493 | 0.0002 |

Dense-GAM beats GRACES on four of five datasets, but the exploratory dataset-level Wilcoxon result (`p=0.125`) is not statistically significant. The evidence is therefore a favorable descriptive trend, not universal superiority. mRMR and ReliefF remain the minimum-latency choices. MEL-Native reaches macro accuracy `0.8281`, selects `1025.4` features on average, and requires `21.07 s` selector time under its nonmatched native formulation.

Files are under `experiments/recent_baselines/`, `results/recent_baselines/`, and `figures/recent_baselines/`.
Because the examined MEL repository did not expose an explicit top-level license, MEL source code is not redistributed; verified retrieval instructions and the experiment-time SHA-256 are provided in `third_party/MEL_official/README.md`.

## Scalable-GAM Variants

| Variant | Graph representation | Execution strategy | Preserved quantity | Intended regime |
|---|---|---|---|---|
| Exact-GAM | Full dense graph | Candidate-wise scalar evaluation | Original dense operator | Fidelity reference |
| Dense-GAM | Full dense graph | Batched numerical evaluation | Exact dense scores | Exact fidelity when memory is affordable |
| Sparse-GAM | Deterministic top-r sparse graph | Sparse batched evaluation | Operator over retained edges | Memory-constrained graphs |
| LSH-GAM | Approximate sparse graph | Hashed candidate-pair construction | Operator over hashed neighbors | Large-p graph construction pressure |
| Full-GAM | Sparse/LSH graph | Finite-budget execution | Same finite-budget wrapper objective | Joint runtime and memory constraints |

### Stored result labels

| Manuscript name | Internal runner label |
|---|---|
| Exact-GAM | `MainGAM-Exact` |
| Dense-GAM | `DenseVector-MainGA` or diagnostic `DenseVector-LocalGA` |
| Sparse-GAM | `SparseVector-MainGA` or diagnostic `SparseVector-LocalGA` |
| LSH-GAM | `LSH-SparseVector-MainGA` |
| Full-GAM | `Sparse-GAM-Full` |

The original labels remain in JSONL records to preserve traceability to the executed code.

---

## Complete Experimental Matrix

### Formal benchmark experiments

| Experiment | Scope | Main purpose | Code / launcher | Retained results |
|---|---|---|---|---|
| Internal fidelity comparison | 15 datasets, 7 formal methods, 10 runs, 5 folds; 5,250 records | Compare Exact/Dense/Sparse/LSH paths under the shared main search driver | `code/run_sparse_gam_main_exact.py`, `experiments/run_main_internal.sh` | `results/main_internal/run_0.jsonl` ... `run_9.jsonl` |
| Strong-baseline comparison | 15 datasets, 8 methods, 5 runs, 5 folds; 3,000 records | Compare Dense-GAM with MI-TopK, mRMR, ReliefF, LASSO, ElasticNet, Linear SVM-L1, and Random Forest | `experiments/run_strong_baselines.sh` | `results/strong_baselines/run_0.jsonl` ... `run_4.jsonl` |
| Recent direct fixed-K comparison | 5 binary HDLSS datasets, 5 methods, 3 runs, 5 folds; 375 records | Compare Dense-GAM with GRACES and fast filters under one fold-safe `p=1000`, `K=20` protocol | `experiments/recent_baselines/run_direct_baselines.py` | `results/recent_baselines/formal_shared_run*_locked_v2.jsonl`, `fixed_k20_summary/` |
| MEL-Native boundary | 5 binary HDLSS datasets, 3 runs, 5 folds; 75 records | Preserve MEL's native variable-length full-space protocol and report it separately from fixed-K ranking | `experiments/recent_baselines/run_direct_baselines.py` | `results/recent_baselines/formal_mel_run*_locked.jsonl`, `mel_summary/` |

### Computational mechanism and scalability

| Experiment | Scope | Main purpose | Code / launcher | Retained results |
|---|---|---|---|---|
| Full-search attribution | colon and DLBCL; 36 fold-level records | Determine whether candidate-wise graph scoring is a realistic bottleneck | `code/run_sparse_gam.py` | `results/diagnostics/E2B_loop_diag.jsonl` |
| P3 fixed-query replay | Arcene, Ovarian, CrohnDisease; 9,000 validated queries plus a separate five-level candidate-count grid | Isolate loop-versus-batch graph scoring with identical queries and verify scale-dependent kernel acceleration | `experiments/06_run_dense_operator_ablation.py`, `experiments/09_run_fixed_query_diagnostics_complete.py`, `analysis/10_plot_fixed_query_diagnostics.py` | `E2B_dense_operator_extended*`, `P3_fixed_query_*`, `P3_candidate_count_scaling.csv`, Figures S4–S6 |
| Candidate-pool scaling | 5 datasets; `p ∈ {500,1000,2000,5000}` | Separate dense latency scaling from sparse/LSH storage behavior | `experiments/run_pool_scaling.sh` | `E3_pool*.jsonl`, `E3_LSH_t8b16_pool*.jsonl` |
| Pure-operator boundary | Fixed queries with `p ∈ {500,1000,2000,5000,10000}` | Audit dense loop/batch agreement, throughput, storage, and sparse/LSH decision boundaries | `experiments/recent_baselines/run_operator_boundary.py` | `results/recent_baselines/operator_boundary_meanpenalty_20260719.jsonl` |
| Convergence and resource boundary | 3 datasets; `p ∈ {1000,2000,5000}`; 243 records | Compare Dense-GAM, Sparse-GAM, and finite-budget Full-GAM | `code/run_sparse_gam.py` | `E2C_pool1000/2000/5000.jsonl` |
| Complete LSH grid | 3 datasets; 3 table counts × 3 bit counts; 405 records | Quantify LSH accuracy, memory, density, and candidate-pair trade-offs | `experiments/run_lsh_grid.sh` | nine `E4_lsh_t*_b*.jsonl` files |

### Factorial and sensitivity experiments

| Experiment | Scope | Main purpose | Code / launcher | Retained results |
|---|---|---|---|---|
| P0 early-stop factorial | Arcene and CrohnDisease; dense/sparse × stop/no-stop; 1,200 records | Separate representation effects from finite-budget stopping | `experiments/04_run_early_stop_factorial.py`, `run_p0_p2_diagnostics.sh` | `P0a/P0b/P0c_factorial_v2.jsonl` |
| P1 sparse top-r sensitivity | Arcene and CrohnDisease; `p ∈ {2000,5000}`; 240 records | Evaluate the nonmonotonic accuracy-storage effect of sparse neighborhood size | `experiments/03_run_sparse_topr_sensitivity.py` | `P1_sparse_topr_v2.jsonl` |
| P2 redundancy-weight sensitivity | colon and Arcene; two representations; five λ values; 300 records | Test representation-dependent redundancy regularization | `experiments/02_run_lambda_sensitivity.py` | `P2a/P2b/P2c_lambda_v2.jsonl` |

### Stability and engineering transfer

| Experiment | Scope | Main purpose | Code / launcher | Retained results |
|---|---|---|---|---|
| Feature-list stability | 15 dataset groups and 8 strong-baseline methods | Compare Jaccard, Kuncheva, overlap, and subset size independently of accuracy | `experiments/analyze_feature_stability.py` | `results/stability/E8_cross_fold_*` |
| Cross-domain engineering validation | SECOM, Steel Plates, Gas Sensor Drift; 6 methods; 270 records | Evaluate transfer under imbalance, multiclass inspection, and batch-aware drift | `experiments/05_cross_domain_validation.py`, `run_cross_domain.sh` | `results/engineering/cross_domain_*.jsonl` |
| Figure reproduction | 15 manuscript figures | Regenerate paper graphics and the source-value audit | `analysis/generate_paper_figures.py` | `figures/paper/`, `analysis/figure_source_audit_v37.json` |

The detailed table/figure-to-file mapping is available in [`docs/EXPERIMENT_MAP.md`](docs/EXPERIMENT_MAP.md).

---

## Repository Structure

```text
scalable-gam/
├── README.md
├── LICENSE
├── CITATION.cff
├── requirements.txt
├── code/
│   ├── run_sparse_gam.py
│   ├── run_sparse_gam_main_exact.py
│   ├── sparse_corr_graph.py
│   ├── vectorized_ops.py
│   └── legacy/
├── experiments/
│   ├── 02_run_lambda_sensitivity.py
│   ├── 03_run_sparse_topr_sensitivity.py
│   ├── 04_run_early_stop_factorial.py
│   ├── 05_cross_domain_validation.py
│   ├── 06_run_dense_operator_ablation.py
│   ├── 09_run_fixed_query_diagnostics_complete.py
│   └── run_*.sh
├── demo/
│   └── quick_verify.py
├── analysis/
│   ├── generate_paper_figures.py
│   ├── 10_plot_fixed_query_diagnostics.py
│   └── figure_source_audit_v37.json
├── configs/
│   └── gas_sensor_batch_splits.json
├── docs/
│   ├── DATASETS.md
│   ├── EXPERIMENT_MAP.md
│   └── REPOSITORY_METADATA.md
├── figures/
│   ├── paper/Figure_01 ... Figure_15 (PNG and PDF)
│   ├── recent_baselines/
│   └── supplement/Figure_S1 ... Figure_S9 (PNG and PDF)
├── results/
│   ├── main_internal/
│   ├── strong_baselines/
│   ├── diagnostics/
│   ├── engineering/
│   ├── recent_baselines/
│   └── stability/
├── tests/
└── tools/
```

---

## Installation

Python 3.10 or newer is recommended.

```bash
unzip Reviewer_Code_and_Results.zip
cd Reviewer_Code_and_Results
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Record the execution environment:

```bash
python tools/export_environment.py --out environment.json
```

---

## Minimal Reproducible Demo

The reviewer demo requires no external dataset:

```bash
python demo/quick_verify.py
```

It verifies:

- dense loop/batch score equivalence;
- identical dense argmax and repeated selection sequence;
- exact sparse and LSH graph construction through the shared interface;
- deterministic finite-budget stopping;
- held-out evaluation with the manuscript's 5-NN Manhattan classifier.

Generate a machine-readable report with:

```bash
python demo/quick_verify.py --json-out demo_report.json
```

Run the unit tests:

```bash
python -m unittest discover -s tests -v
```

The demo is a mechanism and installation check. Its synthetic-data timing and accuracy are not a reproduction of the manuscript's benchmark claims.

---

## Running Full Experiments

Full experiments require provider-sourced CSV datasets. Set the data directory and run a launcher:

```bash
export DATA_DIR=/path/to/prepared/csv_files

bash experiments/run_main_internal.sh
bash experiments/run_strong_baselines.sh
bash experiments/run_operator_replay.sh
bash experiments/run_pool_scaling.sh
bash experiments/run_lsh_grid.sh
bash experiments/run_p0_p2_diagnostics.sh
bash experiments/run_cross_domain.sh
```

Formal experiments use fold-safe preprocessing and fixed seeds. Diagnostic budgets are deliberately kept separate from the main `N=50`, `T=50` fidelity comparison.

---

## Reproducing the Figures

```bash
python analysis/generate_paper_figures.py
```

Generated files are written to `figures/generated/`. The 14 final submission figures are retained in `figures/paper/` as 600-dpi PNG and vector PDF files.

---

## Data Availability and Leakage Control

Raw datasets are not redistributed because licenses differ among providers. Dataset preparation requirements and the Gas Sensor batch-aware protocol are documented in [`docs/DATASETS.md`](docs/DATASETS.md).

All supervised operations are reconstructed inside each outer-training fold:

- scaling and missing-value handling;
- relevance estimation and candidate-pool construction;
- dense, sparse, or LSH graph construction;
- sparse-neighbor retention;
- wrapper search and subset selection.

The held-out outer-test data are used only for final fold evaluation.

Public result copies remove machine-specific path fields only. Experimental values, seeds, selected-feature indices, subset hashes, convergence traces, timings, memory measurements, and predictive metrics are unchanged.

---

## Citation

The manuscript is currently submitted. Review-stage metadata are provided in [`CITATION.cff`](CITATION.cff) and should be updated with the final bibliographic record after acceptance.

---

## License

This project is released under the [MIT License](LICENSE). Dataset licenses remain with their original providers.
