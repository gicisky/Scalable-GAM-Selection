#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
: "${DATA_DIR:?Set DATA_DIR to the benchmark CSV directory}"
OUT_DIR="${OUT_DIR:-${ROOT}/results/local/pool_scaling}"
mkdir -p "${OUT_DIR}"
DATASETS=(
  "colon=colon(62,2000).csv" "DLBCL=DLBCL(77,5469).csv"
  "arcene=arcene(200,10000).csv" "Lung=Lung(202,12601).csv"
  "CrohnDisease=CrohnDisease(127,22283).csv"
)

export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
for pool in 500 1000 2000 5000; do
  python "${ROOT}/code/run_sparse_gam_main_exact.py" \
    --data-dir "${DATA_DIR}" --code-dir "${ROOT}/code/legacy" --filter-dir "${ROOT}/code/legacy" \
    --datasets "${DATASETS[@]}" \
    --methods MainGAM-Exact DenseVector-MainGA SparseVector-MainGA LSH-SparseVector-MainGA \
    --runs 3 --folds 5 --inner-folds 3 --N 20 --T 30 --pool-size "${pool}" \
    --lambda-red 0.6 --top-k sqrt --lsh-tables 8 --lsh-bits 16 \
    --out "${OUT_DIR}/pool_${pool}.jsonl"
done
