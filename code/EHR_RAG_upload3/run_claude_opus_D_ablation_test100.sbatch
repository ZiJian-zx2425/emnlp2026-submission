#!/bin/bash
#SBATCH --job-name=opus_D_ablation
#SBATCH --output=/path/to/project/logs/%x_%j.out
#SBATCH --error=/path/to/project/logs/%x_%j.err
#SBATCH --partition=hpg-default
#SBATCH --cpus-per-task=4
#SBATCH --mem=32gb
#SBATCH --time=08:00:00
#SBATCH --account=ACCOUNT_NAME
#SBATCH --qos=QOS_NAME
set -euo pipefail

# Full 100-patient Opus 4.7 final prediction for D_logitbucket ablations.
#
# Required env:
#   TASK  one of {Readmission30d, ICUTransfer, LongLengthOfStay, MortalityNextAdmission}
#   ARM   one of {D_risk5, D_risk30_cosine5, D_risk30_random5, D_nolrprob, D_nolabel}
#
# Optional:
#   CLAUDE_HOME defaults to account3
#   N defaults to 100
#   POOL defaults to 30

TASK="${TASK:?Set TASK=...}"
ARM="${ARM:?Set ARM=...}"
N="${N:-100}"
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
REUSE_RERANK="${ROOT}/${TASK}/outcome_claude_opus_D_logitbucket_test${N}/rerank_decisions.jsonl"

mkdir -p "${DST_DIR}/prompts" "${DST_DIR}/raw" "${RESULTS}"

export HOME="${CLAUDE_HOME}"
export PATH="$HOME/.bun/bin:<LOCAL_HOME>/.bun/bin:$PATH"

echo "===================================================================="
echo "Date:        $(date)"
echo "Host:        $(hostname)"
echo "TASK:        ${TASK}"
echo "ARM:         ${ARM}"
echo "CLAUDE_HOME: ${HOME}"
echo "PROMPTS:     ${PROMPTS}"
echo "RAW:         ${RAW}"
echo "===================================================================="

if [[ ! -f "${MANIFEST}" ]]; then
  echo "[ERROR] manifest missing: ${MANIFEST}" >&2
  exit 2
fi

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
elif [[ "${ARM}" == "D_logitbucket" ]]; then
  BUILD_ARGS+=(--rerank-dump "${RERANK_DUMP}")
fi

if [[ -s "${PROMPTS}" ]]; then
  echo "[build] reusing existing prompts: ${PROMPTS} ($(wc -l < "${PROMPTS}") rows)"
else
  echo "[build] building prompts ..."
  "${BUILD_ARGS[@]}"
fi

echo ""
echo "[opus] running final per-row inference on $(wc -l < "${PROMPTS}") prompts ..."
rm -f "${RAW}"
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
echo "Done $(date)"
