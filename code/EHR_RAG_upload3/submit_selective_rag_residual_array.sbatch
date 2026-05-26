#!/bin/bash
#SBATCH --job-name=sel_rag_resid
#SBATCH --output=/path/to/project/logs/%x_%A_%a.out
#SBATCH --error=/path/to/project/logs/%x_%A_%a.err
#SBATCH --partition=hpg-default
#SBATCH --array=0-5
#SBATCH --cpus-per-task=2
#SBATCH --mem=8gb
#SBATCH --time=00:30:00
#SBATCH --account=ACCOUNT_NAME
#SBATCH --qos=QOS_NAME
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-/path/to/workspace/.conda/envs/akienv/bin/python3.13}"
ROOT="/path/to/project"
CODE3="${ROOT}/code/EHR_RAG_upload3"
OUT_DIR="${ROOT}/paper/research/analyses/selective_rag_residual"

TASKS=(Readmission30d Readmission30d Readmission30d ICUTransfer ICUTransfer ICUTransfer)
ARMS=(contrastive structured residual_pool contrastive structured residual_pool)

IDX="${SLURM_ARRAY_TASK_ID:-0}"
TASK="${TASKS[$IDX]}"
ARM="${ARMS[$IDX]}"

cd "${ROOT}"
mkdir -p "${OUT_DIR}" "${ROOT}/logs"

echo "Date: $(date)"
echo "Host: $(hostname)"
echo "Task: ${TASK}"
echo "Arm: ${ARM}"

"${PYTHON_BIN}" "${CODE3}/eval_selective_rag_residual.py" \
  --task "${TASK}" \
  --arm "${ARM}" \
  --out-dir "${OUT_DIR}"

echo "Done $(date)"
