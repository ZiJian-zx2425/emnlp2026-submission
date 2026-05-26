#!/usr/bin/env bash
#SBATCH --job-name=readm500_gpt55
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
MODE="${MODE:-evidence_story}"
MODEL="${MODEL:-gpt-5.5}"
TIMEOUT="${TIMEOUT:-600}"
OUT_DIR="${OUT_DIR:-${ROOT}/paper/research/analyses/readmission_${MODE}_500_gpt55}"
TASK_ID="${SLURM_ARRAY_TASK_ID}"
ARM_A="${ARM_A:-A_top10}"
ARM_B="${ARM_B:-B_top30}"

if [ "${TASK_ID}" -lt 10 ]; then
  ARM="${ARM_A}"
  SHARD="${TASK_ID}"
else
  ARM="${ARM_B}"
  SHARD="$((TASK_ID - 10))"
fi

cd "${ROOT}"
mkdir -p "${OUT_DIR}" "${ROOT}/logs"

"${PYTHON_BIN}" "${CODE3}/build_readmission_trace_prompt_residual_judge.py" \
  --arm "${ARM}" \
  --out-dir "${OUT_DIR}" \
  --num-shards 10 \
  --shard-index "${SHARD}" \
  --backend codex \
  --model "${MODEL}" \
  --mode "${MODE}" \
  --timeout "${TIMEOUT}"
