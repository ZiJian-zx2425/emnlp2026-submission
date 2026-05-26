#!/bin/bash
#SBATCH --job-name=codex_D_chunk
#SBATCH --output=/path/to/project/logs/%x_%j.out
#SBATCH --error=/path/to/project/logs/%x_%j.err
#SBATCH --partition=hpg-default
#SBATCH --cpus-per-task=4
#SBATCH --mem=32gb
#SBATCH --time=04:00:00
#SBATCH --account=ACCOUNT_NAME
#SBATCH --qos=QOS_NAME
set -euo pipefail

# GPT-5.5/Codex version of D_logitbucket for one 10-patient chunk.
# Both LLM steps use Codex/GPT-5.5:
#   1) LR-risk-bucket top-30 -> GPT-5.5 rerank top-5
#   2) final probability prediction from selected top-5 examples
#
# Required env:
#   TASK    one of {Readmission30d, MortalityNextAdmission, ICUTransfer, LongLengthOfStay}
#   CHUNK   chunk tag like "000_009"

TASK="${TASK:?Set TASK=...}"
CHUNK="${CHUNK:?Set CHUNK=000_009 or similar}"
ARM="D_logitbucket"
MODEL="${MODEL:-gpt-5.5}"
POOL="${POOL:-30}"

PYTHON_BIN="/path/to/workspace/aki_data_processing/emnlp_rag_gemma_qwen35/bin/python"
CODE3="/path/to/project/code/EHR_RAG_upload3"
ROOT="/path/to/project/results_all/s1_ehrshot/batch_0_19"

INPUT_JSONL="${ROOT}/${TASK}/dataset_all.jsonl"
MANIFEST="${ROOT}/_examples/opus_4arm_test100_manifests/chunks/sample_manifest_${TASK}_chunk_${CHUNK}.json"

DST_DIR="${ROOT}/${TASK}/outcome_codex_gpt55_${ARM}_test100/chunks/chunk_${CHUNK}"
PROMPTS="${DST_DIR}/prompts.jsonl"
RAW="${DST_DIR}/raw.jsonl"
RERANK_DUMP="${DST_DIR}/rerank_decisions.jsonl"

mkdir -p "${DST_DIR}"

source /path/to/workspace/aki_data_processing/codex_cli/activate_codex.sh
NEW_CODEX_BIN=$(ls -d <LOCAL_HOME>/.vscode-server/extensions/openai.chatgpt-*/bin/linux-x86_64/codex 2>/dev/null | sort -V | tail -1)
if [[ -n "${NEW_CODEX_BIN}" ]]; then
  export PATH="$(dirname "${NEW_CODEX_BIN}"):${PATH}"
  CODEX_BIN="${NEW_CODEX_BIN}"
else
  CODEX_BIN="$(command -v codex)"
fi

echo "===================================================================="
echo "Date:        $(date)"
echo "Host:        $(hostname)"
echo "TASK:        ${TASK}    CHUNK: ${CHUNK}"
echo "MODEL:       ${MODEL}"
echo "CODEX_BIN:   ${CODEX_BIN}"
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
  echo "[build] building prompts with GPT-5.5 rerank ..."
  "${PYTHON_BIN}" "${CODE3}/build_prompts_4arm.py" \
      --input-jsonl   "${INPUT_JSONL}" \
      --manifest      "${MANIFEST}" \
      --arm           "${ARM}" \
      --out-prompts   "${PROMPTS}" \
      --top-k         5 \
      --llm-rerank-pool "${POOL}" \
      --rerank-dump   "${RERANK_DUMP}" \
      --rerank-backend codex \
      --codex-bin     "${CODEX_BIN}" \
      --codex-model   "${MODEL}"
fi

echo ""
echo "[codex] running final per-row inference on $(wc -l < "${PROMPTS}") prompts ..."
rm -f "${RAW}"
"${PYTHON_BIN}" "${CODE3}/run_codex_row_inference.py" \
    --prompts "${PROMPTS}" \
    --raw     "${RAW}" \
    --model   "${MODEL}" \
    --delay   1.0

echo ""
echo "Done $(date)"
