# Manuscript v44 evidence map

This file maps the v44 claims to executable scripts and retained result records. Experiment labels are internal provenance identifiers; manuscript terminology is used in the evidence description.

| v44 evidence | Purpose | Executable source | Retained results |
|---|---|---|---|
| Table 6, Figure 2 | Exact/Dense/Sparse/LSH internal comparison, 15 datasets, 10 runs | `code/run_sparse_gam_main_exact.py`, `experiments/run_main_internal.sh` | `results/main_internal/run_0.jsonl` ... `run_9.jsonl` |
| Section 5.1, Table S1A | Dataset-level bootstrap CI, Wilcoxon check, and post-hoc TOST sensitivity | `analysis/analyze_review_evidence.py` | `results/reanalysis/EQUIV_dataset_differences.csv`, `EQUIV_summary.json` |
| Table 7, Figures 3, 12, 13 | Dense-GAM versus eight strong selectors, 15 datasets, 5 runs | `code/run_sparse_gam_main_exact.py`, `experiments/run_strong_baselines.sh` | `results/strong_baselines/run_0.jsonl` ... `run_4.jsonl` |
| Figure 4a | colon/DLBCL full-search scoring attribution | `code/run_sparse_gam.py` | `results/diagnostics/E2B_loop_diag.jsonl` |
| Figure 4b, P3 | Fixed 600-query/fold dense operator replay, 9,000 queries | `experiments/06_run_dense_operator_ablation.py`, `07_analyze_dense_operator_ablation.py`, `experiments/run_operator_replay.sh` | `results/diagnostics/E2B_dense_operator_extended*`, `P3_*` |
| Table 8, Figure 5 | Fixed four-dataset candidate-pool scaling at p=500,1000,2000,5000 | `code/run_sparse_gam_main_exact.py`, `experiments/run_pool_scaling.sh`, `analysis/make_corrected_figure5.py` | `E3_pool*.jsonl`, `E3_LSH_t8b16_pool*.jsonl`, `results/reanalysis/Figure_05_matched_cohort_audit.json` |
| Figure 6, Table 10, Figure 9 | Convergence and dense/sparse/full resource boundary | `code/run_sparse_gam.py` | `E2C_pool1000.jsonl`, `E2C_pool2000.jsonl`, `E2C_pool5000.jsonl` |
| Table 9, Figure 7, P0 | Dense/sparse by stop/no-stop factorial, 1,200 records | `experiments/04_run_early_stop_factorial.py`, `run_p0_p2_diagnostics.sh` | `P0a_factorial_v2.jsonl`, `P0b_factorial_v2.jsonl`, `P0c_factorial_v2.jsonl` |
| Figure 8, P1 | Sparse top-r sensitivity, 240 records | `experiments/03_run_sparse_topr_sensitivity.py`, `run_p0_p2_diagnostics.sh` | `P1_sparse_topr_v2.jsonl` |
| Figure 10 | Complete 3×3 LSH table/bit grid | `code/run_sparse_gam_main_exact.py`, `experiments/run_lsh_grid.sh` | nine `E4_lsh_t*_b*.jsonl` files |
| Table 11, Figure 11 | Protocol-matched Dense-GAM/GRACES/filter comparison, 375 records, plus native MEL boundary, 75 records | `experiments/recent_baselines/run_direct_baselines.py`, `audit_formal_results.py`, `audit_mel_results.py` | `results/recent_baselines/formal_shared_run*_locked_v2.jsonl`, `formal_mel_run*_locked.jsonl`, `fixed_k20_summary/`, `mel_summary/` |
| Table S22, Figure S8 | Pure-operator boundary over p=500–10,000 | `experiments/recent_baselines/run_operator_boundary.py` | `results/recent_baselines/operator_boundary_meanpenalty_20260719.jsonl` |
| Table 12, Figure 12, P2 | Representation-dependent lambda sensitivity, 300 records | `experiments/02_run_lambda_sensitivity.py`, `run_p0_p2_diagnostics.sh` | `P2a_lambda_v2.jsonl`, `P2b_lambda_v2.jsonl`, `P2c_lambda_v2.jsonl` |
| Table 13, Figure 13 | Feature-list stability and perturbation-source decomposition | `experiments/analyze_feature_stability.py`, `analysis/analyze_review_evidence.py` | `results/stability/E8_cross_fold_*`, `results/reanalysis/STABILITY_*` |
| Tables 14–15, Figure 15 | SECOM, Steel Plates, Gas Sensor Drift; 270 records | `experiments/05_cross_domain_validation.py`, `run_cross_domain.sh` | `results/engineering/cross_domain_*.jsonl` |
| Figures 1–15 and S1–S9 | Publication figures and source-value audit | `analysis/generate_paper_figures.py`, `experiments/recent_baselines/build_publication_assets.py` | `figures/paper/`, `figures/supplement/`, `figures/recent_baselines/` |

## Excluded as out of scope

- E1 drafts superseded by the ten-run internal comparison;
- quick-sanity and interrupted-run outputs;
- E2A exploratory runs not cited by v44;
- legacy stability summaries that do not produce Table 12;
- manuscript drafts, rendered pages, editorial audit files, and local logs;
- raw datasets whose redistribution rights remain with their providers.

## Result sanitation

The retained JSONL files contain only repository-relative dataset references; local absolute paths and identity-bearing metadata are removed. The main sanitizer is available at `tools/sanitize_results.py`, and the recent-baseline release logs were sanitized before packaging.
