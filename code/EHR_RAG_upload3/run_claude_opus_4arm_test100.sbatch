#!/bin/bash
#SBATCH --job-name=claude_opus_4arm
#SBATCH --output=/path/to/project/logs/%x_%j.out
#SBATCH --error=/path/to/project/logs/%x_%j.err
#SBATCH --partition=hpg-default
#SBATCH --cpus-per-task=4
#SBATCH --mem=16gb
#SBATCH --time=08:00:00
#SBATCH --account=ACCOUNT_NAME
#SBATCH --qos=QOS_NAME
set -euo pipefail

# Claude Opus 4.7 inference on prebuilt 4-arm prompts.
#
# Required env:
#   TASK   one of {Readmission30d, LongLengthOfStay, ICUTransfer}
#   ARM    one of {baseline, A_taskcond, B_outbal, C_kbfilter}
# Optional:
#   CLAUDE_HOME   defaults to account3 (/path/to/workspace/claude_account3)
#   N             default 100

TASK="${TASK:?Set TASK=...}"
ARM="${ARM:?Set ARM=baseline|A_taskcond|B_outbal|C_kbfilter}"
N="${N:-100}"
CLAUDE_HOME="${CLAUDE_HOME:-/path/to/workspace/claude_account3}"

PYTHON_BIN="/path/to/workspace/aki_data_processing/emnlp_rag_gemma_qwen35/bin/python"
CODE3="/path/to/project/code/EHR_RAG_upload3"
ROOT="/path/to/project/results_all/s1_ehrshot/batch_0_19"

DST_DIR="${ROOT}/${TASK}/outcome_claude_opus_${ARM}_test${N}"
PROMPTS="${DST_DIR}/prompts/prompts_test${N}.jsonl"
RAW="${DST_DIR}/raw/raw_test${N}.jsonl"
RESULTS="${DST_DIR}/results"
mkdir -p "${DST_DIR}/raw" "${RESULTS}"

# Set HOME so claude CLI uses account3 OAuth
export HOME="${CLAUDE_HOME}"

echo "===================================================================="
echo "Host:        $(hostname)"
echo "Date:        $(date)"
echo "Job:         ${SLURM_JOB_NAME:-<local>} (${SLURM_JOB_ID:-na})"
echo "TASK:        ${TASK}"
echo "ARM:         ${ARM}"
echo "N:           ${N}"
echo "CLAUDE_HOME: ${HOME}"
echo "PROMPTS:     ${PROMPTS}"
echo "RAW:         ${RAW}"
echo "===================================================================="

# Verify prompts exist
if [[ ! -s "${PROMPTS}" ]]; then
  echo "[ERROR] prompts file missing: ${PROMPTS}" >&2
  exit 2
fi

# Smoke test the account before mass inference
echo ""
echo "[smoke test] verifying ${HOME}/.claude.json works ..."
SMOKE_OUT=$(<LOCAL_HOME>/.bun/bin/claude --print --model claude-opus-4-7 \
              -p "say only OK" 2>&1 | head -3)
echo "[smoke test] output: ${SMOKE_OUT}"
if ! echo "${SMOKE_OUT}" | grep -qi "ok"; then
  echo "[ERROR] smoke test failed — account may need re-auth" >&2
  exit 3
fi
echo "[smoke test] OK"

echo ""
echo "[opus] running inference ..."
export PATH="$HOME/.bun/bin:<LOCAL_HOME>/.bun/bin:$PATH"
"${PYTHON_BIN}" "${CODE3}/run_claude_row_inference.py" \
    --prompts "${PROMPTS}" \
    --raw     "${RAW}" \
    --model   "claude-opus-4-7" \
    --delay   1.0

echo ""
echo "[finalize] aggregating ..."
"${PYTHON_BIN}" "${CODE3}/run_outcome_codex_proba_short.py" finalize \
    --raw-jsonl "${RAW}" \
    --out-root  "${RESULTS}" \
    --out-tag   "${ARM}_${N}" \
    --task      "${TASK}"

echo ""
echo "✅ Done $(date)"
echo "Results in: ${RESULTS}"
