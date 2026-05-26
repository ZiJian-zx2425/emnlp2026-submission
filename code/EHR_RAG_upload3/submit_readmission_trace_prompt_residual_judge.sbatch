#!/bin/bash
#SBATCH --job-name=readm_tr_res
#SBATCH --output=/path/to/project/logs/%x_%A_%a.out
#SBATCH --error=/path/to/project/logs/%x_%A_%a.err
#SBATCH --partition=hpg-default
#SBATCH --array=0-19
#SBATCH --cpus-per-task=2
#SBATCH --mem=8gb
#SBATCH --time=06:00:00
#SBATCH --account=ACCOUNT_NAME
#SBATCH --qos=QOS_NAME
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-/path/to/workspace/.conda/envs/akienv/bin/python3.13}"
ROOT="/path/to/project"
CODE3="${ROOT}/code/EHR_RAG_upload3"
OUT_DIR="${ROOT}/paper/research/analyses/readmission_trace_prompt_residual_v1"

TASK_ID="${SLURM_ARRAY_TASK_ID}"
if [ "${TASK_ID}" -lt 10 ]; then
  ARM="A_top10"
  SHARD="${TASK_ID}"
else
  ARM="B_top30"
  SHARD="$((TASK_ID - 10))"
fi

cd "${ROOT}"
mkdir -p "${OUT_DIR}" "${ROOT}/logs"

echo "Date: $(date)"
echo "Host: $(hostname)"
echo "Arm: ${ARM}"
echo "Shard: ${SHARD}/10"

"${PYTHON_BIN}" "${CODE3}/build_readmission_trace_prompt_residual_judge.py" \
  --arm "${ARM}" \
  --out-dir "${OUT_DIR}" \
  --num-shards 10 \
  --shard-index "${SHARD}" \
  --model gpt-5.5

echo "Done $(date)"
