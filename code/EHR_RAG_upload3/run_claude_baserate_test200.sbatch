#!/bin/bash
#SBATCH --job-name=claude_baserate_t200
#SBATCH --output=/path/to/project/logs/%x_%j.out
#SBATCH --error=/path/to/project/logs/%x_%j.err
#SBATCH --partition=hpg-default
#SBATCH --cpus-per-task=4
#SBATCH --mem=16gb
#SBATCH --time=04:00:00
#SBATCH --account=ACCOUNT_NAME
#SBATCH --qos=QOS_NAME
set -euo pipefail

# Run Claude Sonnet base-rate prompt experiment on first 200 test patients.
#
# Required env:
#   TASK   one of {Readmission30d, LongLengthOfStay, ICUTransfer}
# Optional env:
#   N      number of patients (default 200)
#
# Source: outcome_claude_sonnet_proba_long_test500/prompts/prompts_val0_0_test0_500.jsonl
# Output: outcome_claude_sonnet_proba_long_baserate_test{N}/{prompts,raw,results}/

TASK="${TASK:?Set TASK=Readmission30d|LongLengthOfStay|ICUTransfer}"
N="${N:-200}"

PYTHON_BIN="/path/to/workspace/aki_data_processing/emnlp_rag_gemma_qwen35/bin/python"
CODE3="/path/to/project/code/EHR_RAG_upload3"
TASK_ROOT="/path/to/project/results_all/s1_ehrshot/batch_0_19/${TASK}"

SRC_DIR="${TASK_ROOT}/outcome_claude_sonnet_proba_long_test500"
DST_DIR="${TASK_ROOT}/outcome_claude_sonnet_proba_long_baserate_test${N}"
SRC_PROMPTS="${SRC_DIR}/prompts/prompts_val0_0_test0_500.jsonl"
DST_PROMPTS="${DST_DIR}/prompts/prompts_val0_0_test0_${N}.jsonl"
DST_RAW="${DST_DIR}/raw/raw_val0_0_test0_${N}.jsonl"
DST_RESULTS="${DST_DIR}/results"

mkdir -p "${DST_DIR}/prompts" "${DST_DIR}/raw" "${DST_RESULTS}"

echo "===================================================================="
echo "Host:      $(hostname)"
echo "Date:      $(date)"
echo "Job:       ${SLURM_JOB_NAME:-<local>} (${SLURM_JOB_ID:-na})"
echo "TASK:      ${TASK}"
echo "N:         ${N}"
echo "SRC:       ${SRC_PROMPTS}"
echo "DST_PRMPT: ${DST_PROMPTS}"
echo "DST_RAW:   ${DST_RAW}"
echo "===================================================================="

# Step 1: build base-rate prompts (200 rows from the 500)
if [[ -s "${DST_PROMPTS}" ]]; then
  echo "[prepare] reusing ${DST_PROMPTS} ($(wc -l < "${DST_PROMPTS}") rows)"
else
  echo "[prepare] generating ${DST_PROMPTS} ..."
  "${PYTHON_BIN}" "${CODE3}/add_baserate_prompts.py" \
      --in  "${SRC_PROMPTS}" \
      --out "${DST_PROMPTS}" \
      --task "${TASK}" \
      --slice "${N}"
fi

# Step 2: run Claude inference (subprocess to claude CLI)
export PATH="$HOME/.bun/bin:$PATH"
echo "[claude] running inference on ${N} prompts ..."
"${PYTHON_BIN}" "${CODE3}/run_claude_row_inference.py" \
    --prompts "${DST_PROMPTS}" \
    --raw "${DST_RAW}" \
    --delay 1.5

# Step 3: finalize
echo "[finalize] aggregating ..."
"${PYTHON_BIN}" "${CODE3}/run_outcome_codex_proba_short.py" finalize \
    --raw-jsonl "${DST_RAW}" \
    --out-root "${DST_RESULTS}" \
    --out-tag "baserate_${N}" \
    --task "${TASK}"

echo "✅ Done $(date)"
echo "Results in: ${DST_RESULTS}"
