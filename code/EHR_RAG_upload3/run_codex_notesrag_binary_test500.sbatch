#!/bin/bash
#SBATCH --job-name=codex_notesrag_binary_t500
#SBATCH --output=/path/to/project/logs/%x_%j.out
#SBATCH --error=/path/to/project/logs/%x_%j.err
#SBATCH --partition=hpg-default
#SBATCH --cpus-per-task=4
#SBATCH --mem=64gb
#SBATCH --time=10:00:00
#SBATCH --account=ACCOUNT_NAME
#SBATCH --qos=QOS_NAME
set -euo pipefail

# Codex GPT-5.5 NotesRAG — FORCED-BINARY-DECISION variant.
# Same prompts/retrieval as the prob version but the LLM must output
# {"decision": 0|1} instead of {"probability": float}.
#
# Required env:
#   TASK   one of {Readmission30d, MortalityNextAdmission}
# Optional:
#   N      number of test patients (default 500)
#   TOP_K  retrieval k (default 5)
#   MAX_NOTE_CHARS  per-note truncation (default 8000)

TASK="${TASK:?Set TASK=Readmission30d|MortalityNextAdmission}"
N="${N:-500}"
TOP_K="${TOP_K:-5}"
MAX_NOTE_CHARS="${MAX_NOTE_CHARS:-8000}"

PYTHON_BIN="/path/to/workspace/aki_data_processing/emnlp_rag_gemma_qwen35/bin/python"
CODE3="/path/to/project/code/EHR_RAG_upload3"
TASK_ROOT="/path/to/project/results_all/s1_ehrshot/batch_0_19/${TASK}"

OUT_ROOT="${TASK_ROOT}/outcome_codex_gpt5_notesrag_binary_test${N}"
PROMPTS_JSONL="${OUT_ROOT}/prompts/prompts_val0_0_test0_${N}.jsonl"
RAW_JSONL="${OUT_ROOT}/raw/raw_val0_0_test0_${N}.jsonl"
RESULTS_DIR="${OUT_ROOT}/results"
METRICS_JSON="${RESULTS_DIR}/binary_metrics_notesrag_binary_${N}.json"

mkdir -p "${OUT_ROOT}/prompts" "${OUT_ROOT}/raw" "${RESULTS_DIR}"

echo "===================================================================="
echo "Host:           $(hostname)"
echo "Date:           $(date)"
echo "Job:            ${SLURM_JOB_NAME:-<local>} (${SLURM_JOB_ID:-na})"
echo "TASK:           ${TASK}"
echo "N:              ${N}"
echo "TOP_K:          ${TOP_K}"
echo "MAX_NOTE_CHARS: ${MAX_NOTE_CHARS}"
echo "OUT_ROOT:       ${OUT_ROOT}"
echo "MODE:           BINARY (forced 0/1 decision)"
echo "===================================================================="

# Step 1: build prompts with forced-binary instruction
if [[ -s "${PROMPTS_JSONL}" ]]; then
  echo "[prepare] reusing ${PROMPTS_JSONL} ($(wc -l < "${PROMPTS_JSONL}") rows)"
else
  echo "[prepare] building binary prompts with DS notes ..."
  "${PYTHON_BIN}" "${CODE3}/prepare_notes_rag_prompts.py" \
      --task           "${TASK}" \
      --n-test         "${N}" \
      --top-k          "${TOP_K}" \
      --max-note-chars "${MAX_NOTE_CHARS}" \
      --binary \
      --out-prompts    "${PROMPTS_JSONL}"
fi

# Step 2: per-row codex inference with --binary parser
echo "[codex] running per-row inference on $(wc -l < "${PROMPTS_JSONL}") prompts ..."
source /path/to/workspace/aki_data_processing/codex_cli/activate_codex.sh
NEW_CODEX_BIN=$(ls -d <LOCAL_HOME>/.vscode-server/extensions/openai.chatgpt-*/bin/linux-x86_64/codex 2>/dev/null | sort -V | tail -1)
if [[ -x "$NEW_CODEX_BIN" ]]; then
  export PATH="$(dirname $NEW_CODEX_BIN):$PATH"
fi
"${PYTHON_BIN}" "${CODE3}/run_codex_row_inference.py" \
    --prompts "${PROMPTS_JSONL}" \
    --raw     "${RAW_JSONL}" \
    --model   "gpt-5.5" \
    --binary \
    --delay   1.0

# Step 3: compute confusion matrix + sens/spec/PPV/NPV/F1/MCC
echo "[eval] computing binary metrics ..."
"${PYTHON_BIN}" "${CODE3}/eval_binary_metrics.py" \
    --raw  "${RAW_JSONL}" \
    --out  "${METRICS_JSON}" \
    --tag  "notesrag_binary_${N}" \
    --task "${TASK}"

echo ""
echo "✅ Done $(date)"
echo "Results in: ${RESULTS_DIR}"
