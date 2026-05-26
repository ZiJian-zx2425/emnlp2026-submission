#!/bin/bash
#SBATCH --job-name=opus_D_chunk
#SBATCH --output=/path/to/project/logs/%x_%j.out
#SBATCH --error=/path/to/project/logs/%x_%j.err
#SBATCH --partition=hpg-default
#SBATCH --cpus-per-task=4
#SBATCH --mem=32gb
#SBATCH --time=02:00:00
#SBATCH --account=ACCOUNT_NAME
#SBATCH --qos=QOS_NAME
set -euo pipefail

# Run a single 10-patient chunk of D_logitbucket. 10 such chunks per task.
#
# Required env:
#   TASK    one of {LongLengthOfStay, ICUTransfer, Readmission30d, MortalityNextAdmission}
#   CHUNK   chunk tag like "000_009"
# Optional:
#   CLAUDE_HOME (default account3)
#   POOL=30

TASK="${TASK:?Set TASK=...}"
CHUNK="${CHUNK:?Set CHUNK=000_009 or similar}"
ARM="D_logitbucket"
POOL="${POOL:-30}"
CLAUDE_HOME="${CLAUDE_HOME:-/path/to/workspace/claude_account3}"

PYTHON_BIN="/path/to/workspace/aki_data_processing/emnlp_rag_gemma_qwen35/bin/python"
CODE3="/path/to/project/code/EHR_RAG_upload3"
ROOT="/path/to/project/results_all/s1_ehrshot/batch_0_19"

INPUT_JSONL="${ROOT}/${TASK}/dataset_all.jsonl"
MANIFEST="${ROOT}/_examples/opus_4arm_test100_manifests/chunks/sample_manifest_${TASK}_chunk_${CHUNK}.json"

DST_DIR="${ROOT}/${TASK}/outcome_claude_opus_${ARM}_test100/chunks/chunk_${CHUNK}"
PROMPTS="${DST_DIR}/prompts.jsonl"
RAW="${DST_DIR}/raw.jsonl"
RERANK_DUMP="${DST_DIR}/rerank_decisions.jsonl"

mkdir -p "${DST_DIR}"

export HOME="${CLAUDE_HOME}"
export PATH="$HOME/.bun/bin:<LOCAL_HOME>/.bun/bin:$PATH"

echo "===================================================================="
echo "Host:        $(hostname)"
echo "Date:        $(date)"
echo "Job:         ${SLURM_JOB_NAME:-<local>} (${SLURM_JOB_ID:-na})"
echo "TASK:        ${TASK}    CHUNK: ${CHUNK}    ACCOUNT: $(basename $HOME)"
echo "MANIFEST:    ${MANIFEST}"
echo "DST_DIR:     ${DST_DIR}"
echo "===================================================================="

if [[ ! -f "${MANIFEST}" ]]; then
  echo "[ERROR] manifest missing: ${MANIFEST}" >&2
  exit 2
fi

# Step 1: build prompts (10 Opus rerank calls)
if [[ -s "${PROMPTS}" ]]; then
  echo "[build] reusing existing prompts ($(wc -l < "${PROMPTS}") rows)"
else
  echo "[build] building prompts ..."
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

# Step 2: per-row Opus 4.7 inference (10 calls)
echo ""
echo "[opus] running per-row inference on $(wc -l < "${PROMPTS}") prompts ..."
"${PYTHON_BIN}" "${CODE3}/run_claude_row_inference.py" \
    --prompts "${PROMPTS}" \
    --raw     "${RAW}" \
    --model   "claude-opus-4-7" \
    --delay   1.0

echo ""
echo "✅ Chunk done $(date)"
echo "Outputs: ${DST_DIR}"
