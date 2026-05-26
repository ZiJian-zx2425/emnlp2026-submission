#!/bin/bash
#SBATCH --job-name=claude_kball_t200
#SBATCH --output=/path/to/project/logs/%x_%j.out
#SBATCH --error=/path/to/project/logs/%x_%j.err
#SBATCH --partition=hpg-default
#SBATCH --cpus-per-task=4
#SBATCH --mem=16gb
#SBATCH --time=06:00:00
#SBATCH --account=ACCOUNT_NAME
#SBATCH --qos=QOS_NAME
set -euo pipefail

# Claude Sonnet inference with base-rate anchor + ALL strong-pos + ALL strong-neg KB.
# (No moderate features, no 4-type balancing — full statistical signal.)
#
# Required env:  TASK   one of {Readmission30d, LongLengthOfStay, ICUTransfer}
# Optional:      N      number of patients (default 200)

TASK="${TASK:?Set TASK=Readmission30d|LongLengthOfStay|ICUTransfer}"
N="${N:-200}"

PYTHON_BIN="/path/to/workspace/aki_data_processing/emnlp_rag_gemma_qwen35/bin/python"
CODE3="/path/to/project/code/EHR_RAG_upload3"
TASK_ROOT="/path/to/project/results_all/s1_ehrshot/batch_0_19/${TASK}"

SRC_PROMPTS="${TASK_ROOT}/outcome_claude_sonnet_proba_long_test500/prompts/prompts_val0_0_test0_500.jsonl"
FEATURES="${TASK_ROOT}/feature_importance/v1_doctext/marginal_features_train.json"
DST_DIR="${TASK_ROOT}/outcome_claude_sonnet_proba_long_baserate_kball_test${N}"
DST_PROMPTS="${DST_DIR}/prompts/prompts_val0_0_test0_${N}.jsonl"
DST_RAW="${DST_DIR}/raw/raw_val0_0_test0_${N}.jsonl"
DST_RESULTS="${DST_DIR}/results"

mkdir -p "${DST_DIR}/prompts" "${DST_DIR}/raw" "${DST_RESULTS}"

echo "===================================================================="
echo "Host:       $(hostname)"
echo "Date:       $(date)"
echo "Job:        ${SLURM_JOB_NAME:-<local>} (${SLURM_JOB_ID:-na})"
echo "TASK:       ${TASK}"
echo "N:          ${N}"
echo "KB mode:    all-strong (ALL strong-pos + ALL strong-neg, no balance)"
echo "DST_DIR:    ${DST_DIR}"
echo "===================================================================="

if [[ -s "${DST_PROMPTS}" ]]; then
  echo "[prepare] reusing ${DST_PROMPTS} ($(wc -l < "${DST_PROMPTS}") rows)"
else
  echo "[prepare] building all-strong KB-augmented prompts ..."
  "${PYTHON_BIN}" "${CODE3}/format_kb_to_prompt.py" \
      --in-prompts    "${SRC_PROMPTS}" \
      --out-prompts   "${DST_PROMPTS}" \
      --features      "${FEATURES}" \
      --task          "${TASK}" \
      --slice         "${N}" \
      --mode          all-strong
fi

export PATH="$HOME/.bun/bin:$PATH"
echo "[claude] running inference on ${N} prompts ..."
"${PYTHON_BIN}" "${CODE3}/run_claude_row_inference.py" \
    --prompts "${DST_PROMPTS}" \
    --raw     "${DST_RAW}" \
    --delay   1.5

echo "[finalize] aggregating ..."
"${PYTHON_BIN}" "${CODE3}/run_outcome_codex_proba_short.py" finalize \
    --raw-jsonl "${DST_RAW}" \
    --out-root  "${DST_RESULTS}" \
    --out-tag   "baserate_kball_${N}" \
    --task      "${TASK}"

echo "✅ Done $(date)"
echo "Results in: ${DST_RESULTS}"
