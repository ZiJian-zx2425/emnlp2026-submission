#!/bin/bash
#SBATCH --job-name=claude_api_proba
#SBATCH --output=/path/to/project/logs/%x_%j.out
#SBATCH --error=/path/to/project/logs/%x_%j.err
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8gb
#SBATCH --time=04:00:00
#SBATCH --partition=hpg-default
#SBATCH --account=ACCOUNT_NAME
#SBATCH --qos=QOS_NAME
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-/path/to/workspace/aki_data_processing/emnlp_rag_gemma_qwen35/bin/python}"
CODE3="/path/to/project/code/EHR_RAG_upload3"

PROMPTS_JSONL="${PROMPTS_JSONL:?Must set PROMPTS_JSONL}"
RAW_JSONL="${RAW_JSONL:?Must set RAW_JSONL}"
START_IDX="${START_IDX:-0}"
MODEL="${MODEL:-claude-sonnet-4-6}"

echo "===================================================================="
echo "Host:        $(hostname)"
echo "Date:        $(date)"
echo "Job:         ${SLURM_JOB_NAME:-local} (${SLURM_JOB_ID:-na})"
echo "PROMPTS:     ${PROMPTS_JSONL}"
echo "RAW:         ${RAW_JSONL}"
echo "START_IDX:   ${START_IDX}"
echo "MODEL:       ${MODEL}"
echo "===================================================================="

mkdir -p "$(dirname "${RAW_JSONL}")"

${PYTHON_BIN} "${CODE3}/run_claude_api_batch_proba.py" \
    --prompts-jsonl "${PROMPTS_JSONL}" \
    --raw-jsonl     "${RAW_JSONL}" \
    --start-idx     "${START_IDX}" \
    --model         "${MODEL}"

echo ""
echo "✅ Done: $(date)"
echo "Raw file rows: $(wc -l < "${RAW_JSONL}")"
