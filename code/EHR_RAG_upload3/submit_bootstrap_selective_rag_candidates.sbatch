#!/bin/bash
#SBATCH --job-name=boot_sel_rag
#SBATCH --output=/path/to/project/logs/%x_%A_%a.out
#SBATCH --error=/path/to/project/logs/%x_%A_%a.err
#SBATCH --partition=hpg-default
#SBATCH --array=0-7
#SBATCH --cpus-per-task=2
#SBATCH --mem=8gb
#SBATCH --time=00:30:00
#SBATCH --account=ACCOUNT_NAME
#SBATCH --qos=QOS_NAME
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-/path/to/workspace/.conda/envs/akienv/bin/python3.13}"
ROOT="/path/to/project"
CODE3="${ROOT}/code/EHR_RAG_upload3"
OUT_DIR="${ROOT}/paper/research/analyses/selective_rag_residual/bootstrap"

cd "${ROOT}"
mkdir -p "${OUT_DIR}" "${ROOT}/logs"

echo "Date: $(date)"
echo "Host: $(hostname)"
echo "Candidate index: ${SLURM_ARRAY_TASK_ID}"

"${PYTHON_BIN}" "${CODE3}/bootstrap_selective_rag_candidates.py" \
  --candidate-index "${SLURM_ARRAY_TASK_ID}" \
  --out-dir "${OUT_DIR}" \
  --n-boot 5000

echo "Done $(date)"
