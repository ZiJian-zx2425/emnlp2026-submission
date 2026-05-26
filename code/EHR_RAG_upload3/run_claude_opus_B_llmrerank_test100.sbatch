#!/bin/bash
#SBATCH --job-name=opus_Bllmrerank
#SBATCH --output=/path/to/project/logs/%x_%j.out
#SBATCH --error=/path/to/project/logs/%x_%j.err
#SBATCH --partition=hpg-default
#SBATCH --cpus-per-task=4
#SBATCH --mem=48gb
#SBATCH --time=06:00:00
#SBATCH --account=ACCOUNT_NAME
#SBATCH --qos=QOS_NAME
set -euo pipefail

# Two-stage B_llmrerank pipeline (top-30 cosine → Opus listwise rerank → top-5
# → final Opus inference).
# Required env: TASK = Readmission30d | LongLengthOfStay | ICUTransfer
# Optional:     N (default 100), CLAUDE_HOME (default account3)

TASK="${TASK:?Set TASK=...}"
N="${N:-100}"
K_POOL="${K_POOL:-30}"
CLAUDE_HOME="${CLAUDE_HOME:-/path/to/workspace/claude_account3}"

PYTHON_BIN="/path/to/workspace/aki_data_processing/emnlp_rag_gemma_qwen35/bin/python"
CODE3="/path/to/project/code/EHR_RAG_upload3"
ROOT="/path/to/project/results_all/s1_ehrshot/batch_0_19"

ARM="B_llmrerank"
DST_DIR="${ROOT}/${TASK}/outcome_claude_opus_${ARM}_test${N}"
PROMPTS="${DST_DIR}/prompts/prompts_test${N}.jsonl"
RERANK_DUMP="${DST_DIR}/rerank/rerank_decisions.jsonl"
RAW="${DST_DIR}/raw/raw_test${N}.jsonl"
RESULTS="${DST_DIR}/results"
MANIFEST="${ROOT}/_examples/opus_4arm_test100_manifests/sample_manifest_${TASK}.json"
INPUT="${ROOT}/${TASK}/dataset_all.jsonl"
mkdir -p "${DST_DIR}/prompts" "${DST_DIR}/rerank" "${DST_DIR}/raw" "${RESULTS}"

# Use account3 for both rerank and final inference
export HOME="${CLAUDE_HOME}"

echo "===================================================================="
echo "Host:        $(hostname)"
echo "Date:        $(date)"
echo "Job:         ${SLURM_JOB_NAME:-<local>} (${SLURM_JOB_ID:-na})"
echo "TASK:        ${TASK}"
echo "N:           ${N}"
echo "K_POOL:      ${K_POOL}  (cosine top-K → Opus picks 5)"
echo "CLAUDE_HOME: ${HOME}"
echo "===================================================================="

# Smoke test
echo ""
echo "[smoke test] verifying ${HOME}/.claude.json ..."
SMOKE_OUT=$(<LOCAL_HOME>/.bun/bin/claude --print --model claude-opus-4-7 \
              -p "say only OK" 2>&1 | head -3)
echo "[smoke test] output: ${SMOKE_OUT}"
if ! echo "${SMOKE_OUT}" | grep -qi "ok"; then
  echo "[ERROR] smoke test failed" >&2
  exit 3
fi

# Stage 1: build B_llmrerank prompts (will call Opus 100 times for rerank)
if [[ -s "${PROMPTS}" ]]; then
  echo "[prepare] reusing ${PROMPTS} ($(wc -l < "${PROMPTS}") rows)"
else
  echo ""
  echo "[prepare] building B_llmrerank prompts (Opus rerank stage) ..."
  "${PYTHON_BIN}" "${CODE3}/build_prompts_4arm.py" \
      --input-jsonl "${INPUT}" \
      --manifest "${MANIFEST}" \
      --arm B_llmrerank \
      --out-prompts "${PROMPTS}" \
      --top-k 5 \
      --llm-rerank-pool "${K_POOL}" \
      --rerank-dump "${RERANK_DUMP}" \
      --claude-bin <LOCAL_HOME>/.bun/bin/claude
fi

# Stage 2: final inference (100 more Opus calls per task)
echo ""
echo "[opus] running final inference ..."
"${PYTHON_BIN}" "${CODE3}/run_claude_row_inference.py" \
    --prompts "${PROMPTS}" \
    --raw     "${RAW}" \
    --model   "claude-opus-4-7" \
    --delay   1.0

# Stage 3: finalize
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
echo "Rerank decisions in: ${RERANK_DUMP}"
