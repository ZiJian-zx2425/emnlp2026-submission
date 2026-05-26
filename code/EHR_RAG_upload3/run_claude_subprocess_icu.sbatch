#!/bin/bash
#SBATCH --job-name=claude_icu_raw
#SBATCH --output=/path/to/project/logs/%x_%j.out
#SBATCH --error=/path/to/project/logs/%x_%j.err
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16gb
#SBATCH --time=10:00:00
#SBATCH --partition=hpg-default
#SBATCH --account=ACCOUNT_NAME
#SBATCH --qos=QOS_NAME
set -euo pipefail

export PATH="$HOME/.bun/bin:$PATH"

PYTHON_BIN="${PYTHON_BIN:-/path/to/workspace/aki_data_processing/emnlp_rag_gemma_qwen35/bin/python}"
CODE3="/path/to/project/code/EHR_RAG_upload3"

PROMPTS="/path/to/project/results_all/s1_ehrshot/batch_0_19/ICUTransfer/outcome_claude_sonnet_thinking_proba_short_pilot200/prompts/prompts_val0_200_test0_200.jsonl"
RAW="/path/to/project/results_all/s1_ehrshot/batch_0_19/ICUTransfer/outcome_claude_sonnet_thinking_proba_short_pilot200/raw/raw_val0_200_test0_200.jsonl"

echo "===================================================================="
echo "Host:    $(hostname)"
echo "Date:    $(date)"
echo "Job:     ${SLURM_JOB_NAME:-<local>} (${SLURM_JOB_ID:-na})"
echo "Prompts: ${PROMPTS}"
echo "Raw:     ${RAW}"
echo "===================================================================="

${PYTHON_BIN} "${CODE3}/run_claude_subprocess_batch.py" \
    --prompts "${PROMPTS}" \
    --raw     "${RAW}"

echo ""
echo "Final raw row count: $(wc -l < "${RAW}")"
echo "Done: $(date)"
