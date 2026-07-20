# Result records used by manuscript v43

- `main_internal/`: 15 datasets, seven formal internal methods, 10 runs and five folds (5,250 records); the four graph-guided variants used by Table 6 contribute 3,000 records.
- `strong_baselines/`: 15 datasets, eight methods, five runs and five folds (3,000 records).
- `diagnostics/`: full-search attribution, fixed-query replay, pool scaling, convergence, P0–P3, and the complete LSH grid. The P3 release includes 9,000 query-level records, 75 retained paired timings, 375 separate candidate-count scaling measurements, metadata, and summary files.
- `engineering/`: 270 SECOM, Steel Plates, and Gas Sensor Drift evaluations.
- `stability/`: the original cross-fold aggregate used by Table 12 and Figure 12.
- `reanalysis/`: the final v43 dataset-level practical-equivalence analysis, seed-versus-fold stability decomposition, fixed four-dataset candidate-pool timing audit, and corrected Figure 5 audit trail. See `reanalysis/README.md`.

Machine-specific path keys were removed. Numerical measurements and scientific records are unchanged. The equivalence margins in `reanalysis/` are explicitly post hoc sensitivity thresholds rather than preregistered confirmatory margins.
