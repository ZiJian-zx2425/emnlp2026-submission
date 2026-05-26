#!/bin/bash
#SBATCH --job-name=claude_opus_D_logitbucket
#SBATCH --output=/path/to/project/logs/%x_%j.out
#SBATCH --error=/path/to/project/logs/%x_%j.err
#SBATCH --partition=hpg-default
#SBATCH --cpus-per-task=4
#SBATCH --mem=32gb
#SBATCH --time=10:00:00
#SBATCH --account=ACCOUNT_NAME
#SBATCH --qos=QOS_NAME
set -euo pipefail

# Claude Opus 4.7 inference on D_logitbucket arm:
#   Stage 1: top-30 train patients by |LR_prob_train - LR_prob_test|
#   Stage 2: Opus 4.7 rerank picks top-5
#   Stage 3: Opus 4.7 final prediction (each neighbour annotated with LR_prob)
#
# Required env:
#   TASK   one of {Readmission30d, MortalityNextAdmission, LongLengthOfStay, ICUTransfer}
# Optional:
#   N             default 100
#   CLAUDE_HOME   defaults to account3 (/path/to/workspace/claude_account3)
#   POOL          rerank candidate pool size (default 30)

TASK="${TASK:?Set TASK=...}"
N="${N:-100}"
ARM="D_logitbucket"
POOL="${POOL:-30}"
CLAUDE_HOME="${CLAUDE_HOME:-/path/to/workspace/claude_account3}"

PYTHON_BIN="/path/to/workspace/aki_data_processing/emnlp_rag_gemma_qwen35/bin/python"
CODE3="/path/to/project/code/EHR_RAG_upload3"
ROOT="/path/to/project/results_all/s1_ehrshot/batch_0_19"

INPUT_JSONL="${ROOT}/${TASK}/dataset_all.jsonl"
MANIFEST="${ROOT}/_examples/opus_4arm_test100_manifests/sample_manifest_${TASK}.json"

DST_DIR="${ROOT}/${TASK}/outcome_claude_opus_${ARM}_test${N}"
PROMPTS="${DST_DIR}/prompts/prompts_test${N}.jsonl"
RAW="${DST_DIR}/raw/raw_test${N}.jsonl"
RESULTS="${DST_DIR}/results"
RERANK_DUMP="${DST_DIR}/rerank_decisions.jsonl"

mkdir -p "${DST_DIR}/prompts" "${DST_DIR}/raw" "${RESULTS}"

export HOME="${CLAUDE_HOME}"
export PATH="$HOME/.bun/bin:<LOCAL_HOME>/.bun/bin:$PATH"

echo "===================================================================="
echo "Host:        $(hostname)"
echo "Date:        $(date)"
echo "Job:         ${SLURM_JOB_NAME:-<local>} (${SLURM_JOB_ID:-na})"
echo "TASK:        ${TASK}"
echo "ARM:         ${ARM}"
echo "POOL:        ${POOL}"
echo "N:           ${N}"
echo "CLAUDE_HOME: ${HOME}"
echo "INPUT:       ${INPUT_JSONL}"
echo "MANIFEST:    ${MANIFEST}"
echo "PROMPTS:     ${PROMPTS}"
echo "RAW:         ${RAW}"
echo "RERANK_DUMP: ${RERANK_DUMP}"
echo "===================================================================="

# Smoke test the account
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

# Step 1: build prompts (calls Opus 4.7 N times for rerank)
if [[ -s "${PROMPTS}" ]]; then
  echo ""
  echo "[build] reusing existing prompts: ${PROMPTS} ($(wc -l < "${PROMPTS}") rows)"
else
  echo ""
  echo "[build] building prompts with LR-bucket retrieval + Opus rerank ..."
  "${PYTHON_BIN}" "${CODE3}/build_prompts_4arm.py" \
      --input-jsonl   "${INPUT_JSONL}" \
      --manifest      "${MANIFEST}" \
      --arm           "${ARM}" \
      --out-prompts   "${PROMPTS}" \
      --top-k         5 \
      --llm-rerank-pool "${POOL}" \
      --rerank-dump   "${RERANK_DUMP}" \
      --claude-bin    "<LOCAL_HOME>/.bun/bin/claude"
fi

# Step 2: per-row Opus 4.7 inference
echo ""
echo "[opus] running per-row inference on $(wc -l < "${PROMPTS}") prompts ..."
"${PYTHON_BIN}" "${CODE3}/run_claude_row_inference.py" \
    --prompts "${PROMPTS}" \
    --raw     "${RAW}" \
    --model   "claude-opus-4-7" \
    --delay   1.0

# Step 3: aggregate metrics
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
