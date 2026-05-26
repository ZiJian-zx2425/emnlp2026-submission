#!/bin/bash
#SBATCH --job-name=claude_readm_v200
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

PYTHON_BIN="/path/to/workspace/aki_data_processing/emnlp_rag_gemma_qwen35/bin/python"
CODE3="/path/to/project/code/EHR_RAG_upload3"

PROMPTS_JSONL="/path/to/project/results_all/s1_ehrshot/batch_0_19/Readmission30d/outcome_claude_sonnet_thinking_proba_short_pilot200/prompts/prompts_val200_400_test200_400.jsonl"
RAW_JSONL="/path/to/project/results_all/s1_ehrshot/batch_0_19/Readmission30d/outcome_claude_sonnet_thinking_proba_short_pilot200/raw/raw_val200_400_test200_400.jsonl"

echo "Host: $(hostname)  Date: $(date)  Job: ${SLURM_JOB_ID:-local}"
echo "Prompts: ${PROMPTS_JSONL}"
echo "Raw out: ${RAW_JSONL}"

${PYTHON_BIN} "${CODE3}/run_claude_api_batch.py" \
    "${PROMPTS_JSONL}" \
    "${RAW_JSONL}"

echo "Done at $(date). Lines in raw: $(wc -l < "${RAW_JSONL}")"
