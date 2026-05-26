#!/bin/bash
#SBATCH --job-name=codex_trace_final
#SBATCH --output=/path/to/project/logs/%x_%A_%a.out
#SBATCH --error=/path/to/project/logs/%x_%A_%a.err
#SBATCH --partition=hpg-default
#SBATCH --array=0-4
#SBATCH --cpus-per-task=2
#SBATCH --mem=12gb
#SBATCH --time=08:00:00
#SBATCH --account=ACCOUNT_NAME
#SBATCH --qos=QOS_NAME
set -euo pipefail

ROUTE="${ROUTE:?Set ROUTE=A or B}"
MODEL="${MODEL:-gpt-5.5}"
export CODEX_HOME="${CODEX_HOME:-/path/to/workspace/codex_account2}"
export HOME="${CODEX_HOME}"
NUM_SHARDS="${NUM_SHARDS:-5}"
SHARD_INDEX="${SHARD_INDEX:-${SLURM_ARRAY_TASK_ID:-0}}"

PYTHON_BIN="${PYTHON_BIN:-/path/to/workspace/aki_data_processing/conda25/bin/python}"
CODE3="/path/to/project/code/EHR_RAG_upload3"
ROOT="/path/to/project/results_all/s1_ehrshot/batch_0_19/Readmission30d"

if [[ "${ROUTE}" == "A" ]]; then
  RUN_DIR="${ROOT}/outcome_codex_gpt55_D_trace_A_top10_repLR500"
elif [[ "${ROUTE}" == "B" ]]; then
  RUN_DIR="${ROOT}/outcome_codex_gpt55_D_trace_B_top30_repLR500"
else
  echo "[error] ROUTE must be A or B, got ${ROUTE}" >&2
  exit 2
fi

PROMPTS="${RUN_DIR}/prompts/prompts_test500.jsonl"
RAW_DIR="${RUN_DIR}/raw"
mkdir -p "${RAW_DIR}"

N_TOTAL=$(wc -l < "${PROMPTS}")
START=$(( SHARD_INDEX * N_TOTAL / NUM_SHARDS ))
END=$(( (SHARD_INDEX + 1) * N_TOTAL / NUM_SHARDS ))
RAW="${RAW_DIR}/raw_shard_${SHARD_INDEX}of${NUM_SHARDS}.jsonl"

echo "===================================================================="
echo "Date:        $(date)"
echo "Host:        $(hostname)"
echo "Job:         ${SLURM_JOB_NAME:-na} (${SLURM_JOB_ID:-na}) array=${SLURM_ARRAY_TASK_ID:-na}"
echo "ROUTE:       ${ROUTE}"
echo "MODEL:       ${MODEL}"
echo "RUN_DIR:     ${RUN_DIR}"
echo "PROMPTS:     ${PROMPTS}"
echo "RAW:         ${RAW}"
echo "SLICE:       ${START}:${END} / ${N_TOTAL}"
echo "===================================================================="

source /path/to/workspace/aki_data_processing/codex_cli/activate_codex.sh

"${PYTHON_BIN}" "${CODE3}/run_codex_row_inference.py" \
  --prompts "${PROMPTS}" \
  --raw "${RAW}" \
  --model "${MODEL}" \
  --start-idx "${START}" \
  --end-idx "${END}" \
  --delay 1.0

echo "Done $(date)"
