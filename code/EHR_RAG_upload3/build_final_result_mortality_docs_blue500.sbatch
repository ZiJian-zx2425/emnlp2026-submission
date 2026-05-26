#!/usr/bin/env bash
#SBATCH --job-name=final_mort_blue500
#SBATCH --output=/path/to/project/logs/%x_%j.out
#SBATCH --error=/path/to/project/logs/%x_%j.err
#SBATCH --partition=hpg-default
#SBATCH --account=ACCOUNT_NAME
#SBATCH --qos=QOS_NAME
#SBATCH --cpus-per-task=8
#SBATCH --mem=192gb
#SBATCH --time=12:00:00

set -euo pipefail

ROOT=/path/to/project
PY=/path/to/workspace/.conda/envs/akienv/bin/python3.13
TASK=MortalityNextAdmission
LR_ROOT="${ROOT}/paper/research/analyses/admissionv4_mortality_lr_variants"
MODEL_PATH="${LR_ROOT}/l2_lbfgs_C1/linear_model_arrays.npz"
OUT_ROOT="${ROOT}/final_result/admissionv4_mortality_test500_docs"

cd "${ROOT}"
mkdir -p logs "${OUT_ROOT}"

if [[ ! -f "${MODEL_PATH}" ]]; then
  "${PY}" \
    code/EHR_RAG_upload3/train_admissionv4_readmission_lr_variants.py \
    --task "${TASK}" \
    --variant l2_lbfgs_C1 \
    --data-root "${ROOT}/results_all/s1_ehrshot_admissionv4" \
    --out-root "${LR_ROOT}" \
    --n-jobs 8
fi

"${PY}" \
  code/EHR_RAG_upload3/build_final_result_readmission_docs.py \
  --task "${TASK}" \
  --sample-size 500 \
  --seed 20260520 \
  --data-root "${ROOT}/results_all/s1_ehrshot_admissionv4" \
  --model-path "${MODEL_PATH}" \
  --notes-path /path/to/restricted_data/MIMICIVnotes/physionet.org/files/mimic-iv-note/2.2/note/discharge.csv.gz \
  --out-root "${OUT_ROOT}" \
  --num-shards 1 \
  --shard-index 0
