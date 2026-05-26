#!/bin/bash
#SBATCH --job-name=gpt55_D_ablation
#SBATCH --output=/path/to/project/logs/%x_%j.out
#SBATCH --error=/path/to/project/logs/%x_%j.err
#SBATCH --partition=hpg-default
#SBATCH --cpus-per-task=4
#SBATCH --mem=32gb
#SBATCH --time=08:00:00
#SBATCH --account=ACCOUNT_NAME
#SBATCH --qos=QOS_NAME
set -euo pipefail

# Full 100-patient GPT-5.5/Codex final prediction for D_logitbucket ablations.
#
# Required env:
#   TASK  one of {Readmission30d, ICUTransfer, LongLengthOfStay, MortalityNextAdmission}
#   ARM   one of {D_risk5, D_risk30_cosine5, D_risk30_random5, D_nolrprob, D_nolabel}
#
# Optional:
#   N defaults to 100
#   POOL defaults to 30
#   MODEL defaults to gpt-5.5

TASK="${TASK:?Set TASK=...}"
ARM="${ARM:?Set ARM=...}"
N="${N:-100}"
POOL="${POOL:-30}"
MODEL="${MODEL:-gpt-5.5}"

PYTHON_BIN="/path/to/workspace/aki_data_processing/emnlp_rag_gemma_qwen35/bin/python"
CODE3="/path/to/project/code/EHR_RAG_upload3"
ROOT="/path/to/project/results_all/s1_ehrshot/batch_0_19"

INPUT_JSONL="${ROOT}/${TASK}/dataset_all.jsonl"
MANIFEST="${ROOT}/_examples/opus_4arm_test100_manifests/sample_manifest_${TASK}.json"

DST_DIR="${ROOT}/${TASK}/outcome_codex_gpt55_${ARM}_test${N}"
PROMPTS="${DST_DIR}/prompts/prompts_test${N}.jsonl"
RAW="${DST_DIR}/raw/raw_test${N}.jsonl"
RESULTS="${DST_DIR}/results"
REUSE_RERANK="${ROOT}/${TASK}/outcome_codex_gpt55_D_logitbucket_test${N}/rerank_decisions.jsonl"

mkdir -p "${DST_DIR}/prompts" "${DST_DIR}/raw" "${RESULTS}"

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
echo "TASK:        ${TASK}"
echo "ARM:         ${ARM}"
echo "MODEL:       ${MODEL}"
echo "CODEX_BIN:   ${CODEX_BIN}"
echo "PROMPTS:     ${PROMPTS}"
echo "RAW:         ${RAW}"
echo "===================================================================="

BUILD_ARGS=(
  "${PYTHON_BIN}" "${CODE3}/build_prompts_4arm.py"
  --input-jsonl "${INPUT_JSONL}"
  --manifest "${MANIFEST}"
  --arm "${ARM}"
  --out-prompts "${PROMPTS}"
  --top-k 5
  --llm-rerank-pool "${POOL}"
)

if [[ "${ARM}" == "D_nolrprob" || "${ARM}" == "D_nolabel" ]]; then
  if [[ ! -s "${REUSE_RERANK}" ]]; then
    echo "[ERROR] reuse rerank file missing: ${REUSE_RERANK}" >&2
    exit 3
  fi
  BUILD_ARGS+=(--reuse-rerank-dump "${REUSE_RERANK}")
fi

if [[ -s "${PROMPTS}" ]]; then
  echo "[build] reusing existing prompts: ${PROMPTS} ($(wc -l < "${PROMPTS}") rows)"
else
  echo "[build] building prompts ..."
  "${BUILD_ARGS[@]}"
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
echo "[finalize] aggregating ..."
"${PYTHON_BIN}" "${CODE3}/run_outcome_codex_proba_short.py" finalize \
    --raw-jsonl "${RAW}" \
    --out-root  "${RESULTS}" \
    --out-tag   "${ARM}_gpt55_${N}" \
    --task      "${TASK}"

echo ""
echo "Done $(date)"
