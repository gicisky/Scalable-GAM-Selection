#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
: "${DATA_DIR:?Set DATA_DIR to the directory containing the 15 benchmark CSV files}"
OUT_DIR="${OUT_DIR:-${ROOT}/results/local/main_internal}"
mkdir -p "${OUT_DIR}"

DATASETS=(
  "colon=colon(62,2000).csv" "SRBCT=SRBCT(83,2308).csv"
  "Leukemia1=Leukemia1(72,5327).csv" "DLBCL=DLBCL(77,5469).csv"
  "9_Tumors=9_Tumors(60,5726).csv" "TOX-171=TOX-171(171,5748).csv"
  "Brain_Tumor1=Brain_Tumor1(90,5920).csv" "CNS=CNS(59,7130).csv"
  "Arcene=arcene(200,10000).csv" "Brain_Tumor_2=Brain_Tumor_2(49,10368).csv"
  "MLL=MLL(71,12583).csv" "Lung=Lung(202,12601).csv"
  "Prostate=Prostate(102,12600).csv" "Ovarian=Ovarian(253,15154).csv"
  "CrohnDisease=CrohnDisease(127,22283).csv"
)

export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
for run in $(seq 0 9); do
  python "${ROOT}/code/run_sparse_gam_main_exact.py" \
    --data-dir "${DATA_DIR}" --code-dir "${ROOT}/code/legacy" --filter-dir "${ROOT}/code/legacy" \
    --datasets "${DATASETS[@]}" \
    --methods MainGAM-Exact DenseVector-MainGA SparseVector-MainGA LSH-SparseVector-MainGA \
    --runs 1 --run-offset "${run}" --folds 5 --inner-folds 5 \
    --N 50 --T 50 --pool-size 1000 --lambda-red 0.6 --top-k sqrt \
    --lsh-tables 8 --lsh-bits 16 --out "${OUT_DIR}/run_${run}.jsonl"
done
