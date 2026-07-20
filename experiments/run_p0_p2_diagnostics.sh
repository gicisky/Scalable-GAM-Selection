#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
: "${DATA_DIR:?Set DATA_DIR to the benchmark CSV directory}"
OUT_DIR="${OUT_DIR:-${ROOT}/results/local/diagnostics}"
mkdir -p "${OUT_DIR}"
COMMON=(--data-dir "${DATA_DIR}" --filter-dir "${ROOT}/code/legacy" --N 50 --T 30 --folds 5 --inner-folds 5 --seed 42)

python "${ROOT}/experiments/04_run_early_stop_factorial.py" "${COMMON[@]}" \
  --datasets "Arcene=arcene(200,10000).csv" "CrohnDisease=CrohnDisease(127,22283).csv" \
  --pools 2000 5000 --runs 5 --out "${OUT_DIR}/P0_factorial.jsonl"

python "${ROOT}/experiments/03_run_sparse_topr_sensitivity.py" "${COMMON[@]}" \
  --datasets "Arcene=arcene(200,10000).csv" "CrohnDisease=CrohnDisease(127,22283).csv" \
  --pools 2000 5000 --r-multipliers 0.5 1.0 2.0 --runs 3 --out "${OUT_DIR}/P1_sparse_topr.jsonl"

python "${ROOT}/experiments/02_run_lambda_sensitivity.py" "${COMMON[@]}" \
  --datasets "colon=colon(62,2000).csv" "Arcene=arcene(200,10000).csv" \
  --pool-size 1000 --lambdas 0 0.2 0.4 0.6 0.8 --methods Dense-GAM Sparse-GAM \
  --runs 3 --out "${OUT_DIR}/P2_lambda.jsonl"
