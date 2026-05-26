#!/bin/bash
#SBATCH --job-name=opus_D_tag_chunk
#SBATCH --output=/path/to/project/logs/%x_%j.out
#SBATCH --error=/path/to/project/logs/%x_%j.err
#SBATCH --partition=hpg-default
#SBATCH --cpus-per-task=4
#SBATCH --mem=32gb
#SBATCH --time=02:00:00
#SBATCH --account=ACCOUNT_NAME
#SBATCH --qos=QOS_NAME
set -euo pipefail

TASK="${TASK:?Set TASK=...}"
CHUNK="${CHUNK:?Set CHUNK=000_009}"
SAMPLE_TAG="${SAMPLE_TAG:?Set SAMPLE_TAG=repLR100}"
ARM="D_logitbucket"
POOL="${POOL:-30}"
CLAUDE_HOME="${CLAUDE_HOME:?Set CLAUDE_HOME to requested Claude account}"

PYTHON_BIN="/path/to/workspace/aki_data_processing/emnlp_rag_gemma_qwen35/bin/python"
CODE3="/path/to/project/code/EHR_RAG_upload3"
ROOT="/path/to/project/results_all/s1_ehrshot/batch_0_19"

INPUT_JSONL="${ROOT}/${TASK}/dataset_all.jsonl"
MANIFEST="${ROOT}/_examples/opus_4arm_test100_manifests/chunks/sample_manifest_${TASK}_${SAMPLE_TAG}_chunk_${CHUNK}.json"

DST_DIR="${ROOT}/${TASK}/outcome_claude_opus_${ARM}_${SAMPLE_TAG}_test100/chunks/chunk_${CHUNK}"
PROMPTS="${DST_DIR}/prompts.jsonl"
RAW="${DST_DIR}/raw.jsonl"
RERANK_DUMP="${DST_DIR}/rerank_decisions.jsonl"

mkdir -p "${DST_DIR}"

export HOME="${CLAUDE_HOME}"
export PATH="$HOME/.bun/bin:<LOCAL_HOME>/.bun/bin:$PATH"

echo "===================================================================="
echo "Date:        $(date)"
echo "Host:        $(hostname)"
echo "TASK:        ${TASK}    SAMPLE_TAG: ${SAMPLE_TAG}    CHUNK: ${CHUNK}"
echo "ACCOUNT:     $(basename "$HOME")"
echo "MANIFEST:    ${MANIFEST}"
echo "DST_DIR:     ${DST_DIR}"
echo "===================================================================="

if [[ ! -f "${MANIFEST}" ]]; then
  echo "[ERROR] manifest missing: ${MANIFEST}" >&2
  exit 2
fi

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

echo ""
echo "[opus] running per-row inference on $(wc -l < "${PROMPTS}") prompts ..."
rm -f "${RAW}"
"${PYTHON_BIN}" "${CODE3}/run_claude_row_inference.py" \
    --prompts "${PROMPTS}" \
    --raw     "${RAW}" \
    --model   "claude-opus-4-7" \
    --delay   1.0

echo ""
echo "Done $(date)"
