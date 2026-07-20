#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
: "${DATA_DIR:?Set DATA_DIR to the engineering CSV directory}"
OUT_DIR="${OUT_DIR:-${ROOT}/results/local/engineering}"
mkdir -p "${OUT_DIR}"
METHODS=(Dense-GAM Sparse-GAM Full-GAM MI-TopK mRMR RandomForest)

python "${ROOT}/experiments/05_cross_domain_validation.py" \
  --data-dir "${DATA_DIR}" --filter-dir "${ROOT}/code/legacy" \
  --datasets SECOM SteelPlates --methods "${METHODS[@]}" \
  --N 50 --T 30 --lambda-red 0.6 --mutation-rate 0.05 --patience 5 --min-delta 1e-4 \
  --runs 3 --folds 5 --inner-folds 5 --out "${OUT_DIR}/secom_steel.jsonl"

python "${ROOT}/experiments/05_cross_domain_validation.py" \
  --data-dir "${DATA_DIR}" --filter-dir "${ROOT}/code/legacy" \
  --datasets GasSensor --methods "${METHODS[@]}" \
  --N 50 --T 30 --lambda-red 0.6 --mutation-rate 0.05 --patience 5 --min-delta 1e-4 \
  --runs 3 --folds 5 --inner-folds 5 --gas-splits "${ROOT}/configs/gas_sensor_batch_splits.json" \
  --out "${OUT_DIR}/gas_sensor.jsonl"
