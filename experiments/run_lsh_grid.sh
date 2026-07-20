#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
: "${DATA_DIR:?Set DATA_DIR to the benchmark CSV directory}"
OUT_DIR="${OUT_DIR:-${ROOT}/results/local/lsh_grid}"
mkdir -p "${OUT_DIR}"
DATASETS=(
  "arcene=arcene(200,10000).csv" "Lung=Lung(202,12601).csv"
  "CrohnDisease=CrohnDisease(127,22283).csv"
)

export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
for tables in 4 8 12; do
  for bits in 8 12 16; do
    python "${ROOT}/code/run_sparse_gam_main_exact.py" \
      --data-dir "${DATA_DIR}" --code-dir "${ROOT}/code/legacy" --filter-dir "${ROOT}/code/legacy" \
      --datasets "${DATASETS[@]}" --methods LSH-SparseVector-MainGA \
      --runs 3 --folds 5 --inner-folds 3 --N 20 --T 30 --pool-size 2000 \
      --lambda-red 0.6 --top-k sqrt --lsh-tables "${tables}" --lsh-bits "${bits}" \
      --out "${OUT_DIR}/lsh_t${tables}_b${bits}.jsonl"
  done
done
