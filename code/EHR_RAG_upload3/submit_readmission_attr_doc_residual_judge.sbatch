#!/bin/bash
#SBATCH --job-name=readm_attrdoc
#SBATCH --output=/path/to/project/logs/%x_%A_%a.out
#SBATCH --error=/path/to/project/logs/%x_%A_%a.err
#SBATCH --partition=hpg-default
#SBATCH --array=0-9
#SBATCH --cpus-per-task=2
#SBATCH --mem=8gb
#SBATCH --time=06:00:00
#SBATCH --account=ACCOUNT_NAME
#SBATCH --qos=QOS_NAME
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-/path/to/workspace/.conda/envs/akienv/bin/python3.13}"
ROOT="/path/to/project"
CODE3="${ROOT}/code/EHR_RAG_upload3"
OUT_DIR="${ROOT}/paper/research/analyses/readmission_attr_doc_residual_v1"

cd "${ROOT}"
mkdir -p "${OUT_DIR}/raw" "${ROOT}/logs"

echo "Date: $(date)"
echo "Host: $(hostname)"
echo "Shard: ${SLURM_ARRAY_TASK_ID}/10"

"${PYTHON_BIN}" "${CODE3}/build_readmission_attr_doc_residual_judge.py" \
  --out-dir "${OUT_DIR}" \
  --num-shards 10 \
  --shard-index "${SLURM_ARRAY_TASK_ID}" \
  --candidate-k 10 \
  --model gpt-5.5

echo "Done $(date)"
