#!/bin/bash
#SBATCH --job-name=claude_icu_batch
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

echo "===================================================================="
echo "Host:  $(hostname)"
echo "Date:  $(date)"
echo "Job:   ${SLURM_JOB_NAME} (${SLURM_JOB_ID})"
echo "===================================================================="

export PATH="$HOME/.bun/bin:$PATH"

PYTHON_BIN="/path/to/workspace/aki_data_processing/emnlp_rag_gemma_qwen35/bin/python"
CODE3="/path/to/project/code/EHR_RAG_upload3"

PROMPTS="/path/to/project/results_all/s1_ehrshot/batch_0_19/ICUTransfer/outcome_claude_sonnet_proba_long_test500/prompts/prompts_val0_0_test0_500.jsonl"
RAW_OUT="/path/to/project/results_all/s1_ehrshot/batch_0_19/ICUTransfer/outcome_claude_sonnet_proba_long_test500/raw/raw_val0_0_test0_500.jsonl"

echo "Prompts: ${PROMPTS}"
echo "Raw out: ${RAW_OUT}"
echo "Prompts rows: $(wc -l < "${PROMPTS}")"
echo "Raw rows before: $(wc -l < "${RAW_OUT}" 2>/dev/null || echo 0)"

${PYTHON_BIN} "${CODE3}/run_claude_api_batch.py" \
    "${PROMPTS}" \
    "${RAW_OUT}"

echo ""
echo "Raw rows after: $(wc -l < "${RAW_OUT}")"
echo "Done: $(date)"
