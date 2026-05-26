#!/usr/bin/env bash
#SBATCH --job-name=mort30_prep
#SBATCH --output=/path/to/project/logs/%x_%A.out
#SBATCH --error=/path/to/project/logs/%x_%A.err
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
MODEL_PATH="${ROOT}/paper/research/analyses/admissionv4_mortality_postdischarge_lr_variants/l2_lbfgs_C1/linear_model_arrays.npz"
DOC_ROOT="${ROOT}/final_result/admissionv4_mortality30_test500_docs"
STEP_ROOT="${ROOT}/final_result_afterconversation/mortality30_step1"
NOTES=/path/to/restricted_data/MIMICIVnotes/physionet.org/files/mimic-iv-note/2.2/note/discharge.csv.gz

cd "${ROOT}"
mkdir -p logs "${DOC_ROOT}" "${STEP_ROOT}"

"${PY}" \
  code/EHR_RAG_upload3/build_final_result_readmission_docs.py \
  --task "${TASK}" \
  --sample-size 500 \
  --seed 20260520 \
  --data-root "${ROOT}/results_all/s1_ehrshot_admissionv4" \
  --model-path "${MODEL_PATH}" \
  --notes-path "${NOTES}" \
  --out-root "${DOC_ROOT}" \
  --num-shards 1 \
  --shard-index 0

"${PY}" \
  code/EHR_RAG_upload3/prepare_afterconversation_mortality30_step1.py \
  --case-index "${DOC_ROOT}/case_index.jsonl" \
  --notes-path "${NOTES}" \
  --out-dir "${STEP_ROOT}" \
  --top-k 5
