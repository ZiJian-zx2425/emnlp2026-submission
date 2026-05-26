#!/bin/bash
#SBATCH --job-name=claude_infer_rows
#SBATCH --output=/path/to/project/logs/%x_%j.out
#SBATCH --error=/path/to/project/logs/%x_%j.err
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8gb
#SBATCH --time=12:00:00
#SBATCH --partition=hpg-default
#SBATCH --account=ACCOUNT_NAME
#SBATCH --qos=QOS_NAME
set -euo pipefail

# Required env vars:
#   PROMPTS_JSONL   absolute path to the prompts file
#   RAW_JSONL       absolute path to the raw output file (appended to)
# Optional:
#   START_IDX       line index in prompts file to start from (default 0)
#   MAX_ROWS        max rows to process (default 999999)

PYTHON_BIN="${PYTHON_BIN:-/path/to/workspace/aki_data_processing/emnlp_rag_gemma_qwen35/bin/python}"
CODE3="/path/to/project/code/EHR_RAG_upload3"
PROMPTS_JSONL="${PROMPTS_JSONL:?Must set PROMPTS_JSONL}"
RAW_JSONL="${RAW_JSONL:?Must set RAW_JSONL}"
START_IDX="${START_IDX:-0}"
MAX_ROWS="${MAX_ROWS:-999999}"

export PATH="$HOME/.bun/bin:$PATH"

echo "===================================================================="
echo "Host:          $(hostname)"
echo "Date:          $(date)"
echo "Job:           ${SLURM_JOB_NAME:-<local>} (${SLURM_JOB_ID:-na})"
echo "PROMPTS_JSONL: ${PROMPTS_JSONL}"
echo "RAW_JSONL:     ${RAW_JSONL}"
echo "START_IDX:     ${START_IDX}"
echo "MAX_ROWS:      ${MAX_ROWS}"
echo "===================================================================="

mkdir -p "$(dirname "${RAW_JSONL}")"

${PYTHON_BIN} "${CODE3}/run_claude_inference_rows.py" \
    --prompts "${PROMPTS_JSONL}" \
    --raw     "${RAW_JSONL}" \
    --start-idx "${START_IDX}" \
    --max-rows  "${MAX_ROWS}"

echo ""
echo "Final row count: $(wc -l < "${RAW_JSONL}")"
echo "Done: $(date)"
