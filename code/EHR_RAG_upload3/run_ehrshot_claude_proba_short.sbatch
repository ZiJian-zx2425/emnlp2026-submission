#!/bin/bash
#SBATCH --job-name=claude_proba_short
#SBATCH --output=/path/to/project/logs/%x_%j.out
#SBATCH --error=/path/to/project/logs/%x_%j.err
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32gb
#SBATCH --time=08:00:00
#SBATCH --partition=hpg-default
#SBATCH --account=ACCOUNT_NAME
#SBATCH --qos=QOS_NAME
set -euo pipefail

# Claude Code CLI variant of run_ehrshot_codex_proba_short.sbatch. Same
# prepare / exec / finalize structure, same resume semantics, different CLI.
#
#   1. prepare  — build prompts for the requested slice (reused py script)
#   2. claude   — run Claude CLI (sonnet) against those prompts, appending verdicts
#   3. finalize — aggregate verdicts across ALL chunks into one csv
#
# Required env vars:
#   RUN_DIR       relative task dir under EMNLP2026/results_all
#                   (e.g. s1_ehrshot_patientlevel/batch_0_19/LongLengthOfStay)
#   VAL_RANGE     "start:end" for this chunk (default "0:200")
#   TEST_RANGE    "start:end" for this chunk (default "0:200")
#   SUFFIX        optional subdir suffix under the outcome directory
#                   (e.g. "_pilot200")

PYTHON_BIN="${PYTHON_BIN:-/path/to/workspace/aki_data_processing/emnlp_rag/bin/python}"
CODE3="/path/to/project/code/EHR_RAG_upload3"
RUN_DIR="${RUN_DIR:?Must set RUN_DIR}"
SUFFIX="${SUFFIX:-}"
VAL_RANGE="${VAL_RANGE:-0:200}"
TEST_RANGE="${TEST_RANGE:-0:200}"
TOP_K="${TOP_K:-5}"
SEED="${SEED:-42}"
PROMPT_STYLE="${PROMPT_STYLE:-short}"   # "short" (default) | "long" (no truncation, free reasoning)

WINDOW_ROOT="/path/to/project/results_all/${RUN_DIR}"
INPUT_JSONL="${WINDOW_ROOT}/dataset_all.jsonl"
OUT_ROOT="${WINDOW_ROOT}/outcome_claude_sonnet_proba_${PROMPT_STYLE}${SUFFIX}"
PROMPTS_DIR="${OUT_ROOT}/prompts"
RAW_DIR="${OUT_ROOT}/raw"
RESULTS_DIR="${OUT_ROOT}/results"
mkdir -p "${PROMPTS_DIR}" "${RAW_DIR}" "${RESULTS_DIR}"

VTAG="$(echo "${VAL_RANGE}"  | tr ':' '_')"
TTAG="$(echo "${TEST_RANGE}" | tr ':' '_')"
CHUNK_TAG="val${VTAG}_test${TTAG}"
PROMPTS_JSONL="${PROMPTS_DIR}/prompts_${CHUNK_TAG}.jsonl"
RAW_JSONL="${RAW_DIR}/raw_${CHUNK_TAG}.jsonl"

echo "===================================================================="
echo "Host:          $(hostname)"
echo "Date:          $(date)"
echo "Job:           ${SLURM_JOB_NAME:-<local>} (${SLURM_JOB_ID:-na})"
echo "RUN_DIR:       ${RUN_DIR}"
echo "VAL_RANGE:     ${VAL_RANGE}"
echo "TEST_RANGE:    ${TEST_RANGE}"
echo "OUT_ROOT:      ${OUT_ROOT}"
echo "PROMPTS_JSONL: ${PROMPTS_JSONL}"
echo "RAW_JSONL:     ${RAW_JSONL}"
echo "===================================================================="

# ─────────── Step 1: prepare (skip if prompts already exist) ───────────
# The prepare step is model-agnostic; we reuse the codex prepare script.
if [[ -s "${PROMPTS_JSONL}" ]]; then
  echo "[prepare] reusing existing ${PROMPTS_JSONL}  ($(wc -l < "${PROMPTS_JSONL}") rows)"
else
  echo "[prepare] writing ${PROMPTS_JSONL} (style=${PROMPT_STYLE}) ..."
  ${PYTHON_BIN} "${CODE3}/run_outcome_codex_proba_short.py" prepare \
      --input-jsonl "${INPUT_JSONL}" \
      --out-prompts "${PROMPTS_JSONL}" \
      --val-range "${VAL_RANGE}" \
      --test-range "${TEST_RANGE}" \
      --top-k "${TOP_K}" \
      --seed "${SEED}" \
      --prompt-style "${PROMPT_STYLE}"
fi

MANIFEST="${WINDOW_ROOT}/dataset_manifest.json"
TASK_NAME="$(${PYTHON_BIN} -c "import json,sys; print(json.load(open(sys.argv[1]))['task'])" "${MANIFEST}")"
echo "[prepare] task = ${TASK_NAME}"

# ─────────── Step 2: run Claude CLI (appends to raw_jsonl) ───────────
n_prompts=$(wc -l < "${PROMPTS_JSONL}")
n_raw=0
[[ -s "${RAW_JSONL}" ]] && n_raw=$(wc -l < "${RAW_JSONL}")
if (( n_raw >= n_prompts )); then
  echo "[claude] raw rows (${n_raw}) already >= prompts (${n_prompts}); skipping claude exec."
else
  echo "[claude] dispatching ${n_prompts} prompts (already have ${n_raw}) ..."
  bash "${CODE3}/run_ehrshot_claude_exec_batch.sh" "${PROMPTS_JSONL}" "${RAW_JSONL}"
fi

# ─────────── Step 3: finalize across ALL raw chunks ───────────
# Reuse the codex finalize code — schema is identical.
echo "[finalize] aggregating all raw chunks in ${RAW_DIR}"
${PYTHON_BIN} "${CODE3}/run_outcome_codex_proba_short.py" finalize \
    --raw-jsonl ${RAW_DIR}/raw_*.jsonl \
    --out-root "${RESULTS_DIR}" \
    --out-tag "all_chunks" \
    --task "${TASK_NAME}"

echo ""
echo "✅ Pipeline end: $(date)"
