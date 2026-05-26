#!/bin/bash
#SBATCH --job-name=codex_bin_shard
#SBATCH --output=/path/to/project/logs/%x_%j.out
#SBATCH --error=/path/to/project/logs/%x_%j.err
#SBATCH --partition=hpg-default
#SBATCH --cpus-per-task=2
#SBATCH --mem=16gb
#SBATCH --time=04:00:00
#SBATCH --account=ACCOUNT_NAME
#SBATCH --qos=QOS_NAME
set -euo pipefail

# One shard of binary-decision codex inference.
# Required env: TASK, SHARD (0..NSHARDS-1)
# Optional: NSHARDS (5), N (500), MODEL (gpt-5.5)

TASK="${TASK:?Set TASK=Readmission30d|MortalityNextAdmission}"
SHARD="${SHARD:?Set SHARD=0..NSHARDS-1}"
NSHARDS="${NSHARDS:-5}"
N="${N:-500}"
MODEL="${MODEL:-gpt-5.5}"

PER_SHARD=$(( N / NSHARDS ))
START=$(( SHARD * PER_SHARD ))
END=$(( START + PER_SHARD ))
if [[ "${SHARD}" -eq $(( NSHARDS - 1 )) ]]; then
  END="${N}"   # last shard absorbs remainder
fi

PYTHON_BIN="/path/to/workspace/aki_data_processing/emnlp_rag_gemma_qwen35/bin/python"
CODE3="/path/to/project/code/EHR_RAG_upload3"
TASK_ROOT="/path/to/project/results_all/s1_ehrshot/batch_0_19/${TASK}"
OUT_ROOT="${TASK_ROOT}/outcome_codex_gpt5_notesrag_binary_test${N}"
PROMPTS_JSONL="${OUT_ROOT}/prompts/prompts_val0_0_test0_${N}.jsonl"
RAW_JSONL="${OUT_ROOT}/raw/raw_shard${SHARD}_of${NSHARDS}_${START}_${END}.jsonl"

mkdir -p "${OUT_ROOT}/raw"

if [[ ! -s "${PROMPTS_JSONL}" ]]; then
  echo "[shard ${SHARD}] FATAL: prompts file missing: ${PROMPTS_JSONL}" >&2
  exit 1
fi

echo "===================================================================="
echo "TASK:     ${TASK}"
echo "SHARD:    ${SHARD}/${NSHARDS}   slice prompts[${START}:${END}]  (${PER_SHARD} rows)"
echo "PROMPTS:  ${PROMPTS_JSONL}"
echo "RAW OUT:  ${RAW_JSONL}"
echo "===================================================================="

source /path/to/workspace/aki_data_processing/codex_cli/activate_codex.sh
NEW_CODEX_BIN=$(ls -d <LOCAL_HOME>/.vscode-server/extensions/openai.chatgpt-*/bin/linux-x86_64/codex 2>/dev/null | sort -V | tail -1)
if [[ -x "$NEW_CODEX_BIN" ]]; then
  export PATH="$(dirname $NEW_CODEX_BIN):$PATH"
fi

"${PYTHON_BIN}" "${CODE3}/run_codex_row_inference.py" \
    --prompts   "${PROMPTS_JSONL}" \
    --raw       "${RAW_JSONL}" \
    --model     "${MODEL}" \
    --binary \
    --delay     1.0 \
    --start-idx "${START}" \
    --end-idx   "${END}"

echo "✅ shard ${SHARD} done $(date)  rows=$(wc -l < "${RAW_JSONL}")"
