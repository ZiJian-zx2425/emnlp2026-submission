#!/bin/bash
#SBATCH --job-name=claude_proba_long
#SBATCH --output=/path/to/project/logs/%x_%j.out
#SBATCH --error=/path/to/project/logs/%x_%j.err
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16gb
#SBATCH --time=08:00:00
#SBATCH --partition=hpg-default
#SBATCH --account=ACCOUNT_NAME
#SBATCH --qos=QOS_NAME
set -euo pipefail

# ── env ──────────────────────────────────────────────────────────────────────
PYTHON_BIN="${PYTHON_BIN:-/path/to/workspace/aki_data_processing/emnlp_rag_gemma_qwen35/bin/python}"
CODE3="/path/to/project/code/EHR_RAG_upload3"

# Put claude CLI (bun-installed) on PATH
export PATH="$HOME/.bun/bin:$PATH"

# ── paths (hardcoded for this specific run) ───────────────────────────────────
PROMPTS_JSONL="/path/to/project/results_all/s1_ehrshot/batch_0_19/ICUTransfer/outcome_claude_sonnet_proba_long_pilot200/prompts/prompts_val0_200_test0_200.jsonl"
RAW_JSONL="/path/to/project/results_all/s1_ehrshot/batch_0_19/ICUTransfer/outcome_claude_sonnet_proba_long_pilot200/raw/raw_val0_200_test0_200.jsonl"

echo "===================================================================="
echo "Host:          $(hostname)"
echo "Date:          $(date)"
echo "Job:           ${SLURM_JOB_NAME:-<local>} (${SLURM_JOB_ID:-na})"
echo "PROMPTS_JSONL: ${PROMPTS_JSONL}"
echo "RAW_JSONL:     ${RAW_JSONL}"
echo "===================================================================="

# Verify claude CLI is present
if ! command -v claude >/dev/null 2>&1; then
    echo "ERROR: claude CLI not found on PATH after export. Aborting." >&2
    exit 2
fi
echo "claude path: $(which claude)"

mkdir -p "$(dirname "${RAW_JSONL}")"

# Resume: check how many rows are already done
N_DONE=0
[[ -s "${RAW_JSONL}" ]] && N_DONE=$(wc -l < "${RAW_JSONL}")
N_TOTAL=$(wc -l < "${PROMPTS_JSONL}")
echo "Rows already done: ${N_DONE} / ${N_TOTAL}"

if (( N_DONE >= N_TOTAL )); then
    echo "Nothing to do — raw already complete."
    exit 0
fi

# ── run row-by-row processor ─────────────────────────────────────────────────
${PYTHON_BIN} "${CODE3}/run_claude_proba_long_rowbyrow.py" \
    --prompts "${PROMPTS_JSONL}" \
    --raw     "${RAW_JSONL}" \
    --start   "${N_DONE}"

echo ""
echo "Final raw row count: $(wc -l < "${RAW_JSONL}")"
echo "✅ Done: $(date)"
