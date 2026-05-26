#!/bin/bash
#SBATCH --job-name=claude_proba_long_los500
#SBATCH --output=/path/to/project/logs/%x_%j.out
#SBATCH --error=/path/to/project/logs/%x_%j.err
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16gb
#SBATCH --time=02:00:00
#SBATCH --partition=hpg-default
#SBATCH --account=ACCOUNT_NAME
#SBATCH --qos=QOS_NAME
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-/path/to/workspace/aki_data_processing/emnlp_rag_gemma_qwen35/bin/python}"
CODE3="/path/to/project/code/EHR_RAG_upload3"

export PATH="$HOME/.bun/bin:$PATH"

PROMPTS_JSONL="/path/to/project/results_all/s1_ehrshot/batch_0_19/LongLengthOfStay/outcome_claude_sonnet_proba_long_test500/prompts/prompts_val0_0_test0_500.jsonl"
RAW_JSONL="/path/to/project/results_all/s1_ehrshot/batch_0_19/LongLengthOfStay/outcome_claude_sonnet_proba_long_test500/raw/raw_val0_0_test0_500.jsonl"

echo "===================================================================="
echo "Host:          $(hostname)"
echo "Date:          $(date)"
echo "Job:           ${SLURM_JOB_NAME:-<local>} (${SLURM_JOB_ID:-na})"
echo "PROMPTS_JSONL: ${PROMPTS_JSONL}"
echo "RAW_JSONL:     ${RAW_JSONL}"
echo "===================================================================="

if ! command -v claude >/dev/null 2>&1; then
    echo "ERROR: claude CLI not found on PATH. Aborting." >&2
    exit 2
fi
echo "claude path: $(which claude)"

mkdir -p "$(dirname "${RAW_JSONL}")"

N_DONE=0
[[ -s "${RAW_JSONL}" ]] && N_DONE=$(wc -l < "${RAW_JSONL}")
N_TOTAL=$(wc -l < "${PROMPTS_JSONL}")
echo "Rows already done: ${N_DONE} / ${N_TOTAL}"

if (( N_DONE >= N_TOTAL )); then
    echo "Nothing to do — raw already complete."
    exit 0
fi

${PYTHON_BIN} "${CODE3}/run_claude_proba_long_rowbyrow.py" \
    --prompts "${PROMPTS_JSONL}" \
    --raw     "${RAW_JSONL}" \
    --start   "${N_DONE}"

echo ""
echo "Final raw row count: $(wc -l < "${RAW_JSONL}")"
echo "✅ Done: $(date)"
