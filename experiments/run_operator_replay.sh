#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
: "${DATA_DIR:?Set DATA_DIR to the benchmark CSV directory}"
OUT="${OUT:-${ROOT}/results/local/operator_replay.jsonl}"
PREFIX="${SUMMARY_PREFIX:-${ROOT}/results/local/operator_replay}"
mkdir -p "$(dirname "${OUT}")"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONHASHSEED=0

python "${ROOT}/experiments/06_run_dense_operator_ablation.py" \
  --data-dir "${DATA_DIR}" --filter-dir "${ROOT}/code/legacy" \
  --datasets "arcene=arcene(200,10000).csv" "Ovarian=Ovarian(253,15154).csv" "CrohnDisease=CrohnDisease(127,22283).csv" \
  --pool-size 1000 --folds 5 --runs 1 --N 20 --T 30 \
  --candidate-count 400 --context-size 10 --lambda-red 0.6 \
  --timing-repeats 5 --warmup-repeats 1 --seed 42 --overwrite --out "${OUT}"

python "${ROOT}/experiments/07_analyze_dense_operator_ablation.py" --input "${OUT}" --out-prefix "${PREFIX}"
