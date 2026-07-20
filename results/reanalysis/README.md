# Final review-risk reanalysis

This directory contains the auditable post-hoc analyses added during the final manuscript consistency review.

- `EQUIV_dataset_differences.csv` contains the 15 paired Dense-GAM minus Exact-GAM dataset-level accuracy differences.
- `EQUIV_summary.json` reports the mean difference, bootstrap confidence interval, Wilcoxon result, and post-hoc TOST sensitivity analyses.
- `STABILITY_decomposed_pairs.csv` contains pairwise same-fold/different-seed and same-seed/different-fold stability records.
- `STABILITY_by_dataset_method.csv` and `STABILITY_macro_by_method.csv` provide dataset and macro summaries.
- `TIMING_E3_records.csv` and `TIMING_E3_summary.csv` expose the fixed-cohort timing components used to interpret Figure 5.
- `Figure_05_matched_cohort_audit.json` records the four-dataset cohort and the exact plotting aggregates.
- `REVIEW_EVIDENCE_DIGEST.json` records source-file hashes and headline outputs.

The TOST margins are explicitly post hoc sensitivity thresholds, not preregistered confirmatory margins. The candidate-pool scaling points use the same four datasets at every requested pool size; `colon` is excluded because its 2,000 original features would clip the requested 5,000-feature condition.

Reproduce these files from the packaged raw results with:

```bash
python analysis/analyze_review_evidence.py
python analysis/make_corrected_figure5.py
```

Paths in the scripts are resolved relative to the reviewer repository when run there.
