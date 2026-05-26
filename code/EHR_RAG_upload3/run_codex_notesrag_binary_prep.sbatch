#!/bin/bash
#SBATCH --job-name=codex_bin_prep
#SBATCH --output=/path/to/project/logs/%x_%j.out
#SBATCH --error=/path/to/project/logs/%x_%j.err
#SBATCH --partition=hpg-default
#SBATCH --cpus-per-task=2
#SBATCH --mem=32gb
#SBATCH --time=01:00:00
#SBATCH --account=ACCOUNT_NAME
#SBATCH --qos=QOS_NAME
set -euo pipefail

# Only builds the prompts JSONL with --binary instruction. No codex inference.
# Required env: TASK
# Optional: N (500), TOP_K (5), MAX_NOTE_CHARS (8000)

TASK="${TASK:?Set TASK=Readmission30d|MortalityNextAdmission}"
N="${N:-500}"
TOP_K="${TOP_K:-5}"
MAX_NOTE_CHARS="${MAX_NOTE_CHARS:-8000}"

PYTHON_BIN="/path/to/workspace/aki_data_processing/emnlp_rag_gemma_qwen35/bin/python"
CODE3="/path/to/project/code/EHR_RAG_upload3"
TASK_ROOT="/path/to/project/results_all/s1_ehrshot/batch_0_19/${TASK}"
OUT_ROOT="${TASK_ROOT}/outcome_codex_gpt5_notesrag_binary_test${N}"
PROMPTS_JSONL="${OUT_ROOT}/prompts/prompts_val0_0_test0_${N}.jsonl"

mkdir -p "${OUT_ROOT}/prompts" "${OUT_ROOT}/raw" "${OUT_ROOT}/results"

if [[ -s "${PROMPTS_JSONL}" ]]; then
  echo "[prep] reusing ${PROMPTS_JSONL} ($(wc -l < "${PROMPTS_JSONL}") rows)"
else
  echo "[prep] building binary prompts for ${TASK} ..."
  "${PYTHON_BIN}" "${CODE3}/prepare_notes_rag_prompts.py" \
      --task           "${TASK}" \
      --n-test         "${N}" \
      --top-k          "${TOP_K}" \
      --max-note-chars "${MAX_NOTE_CHARS}" \
      --binary \
      --out-prompts    "${PROMPTS_JSONL}"
fi

echo "✅ prep done $(date)  rows=$(wc -l < "${PROMPTS_JSONL}")"
