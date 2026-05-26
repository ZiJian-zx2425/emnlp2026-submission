#!/usr/bin/env bash
#SBATCH --job-name=l2note_gpt
#SBATCH --output=/path/to/project/logs/%x_%A_%a.out
#SBATCH --error=/path/to/project/logs/%x_%A_%a.err
#SBATCH --partition=hpg-default
#SBATCH --account=ACCOUNT_NAME
#SBATCH --qos=QOS_NAME
#SBATCH --cpus-per-task=2
#SBATCH --mem=12gb
#SBATCH --time=02:00:00
#SBATCH --array=0-9

set -euo pipefail
cd /path/to/project
mkdir -p logs

OUT_ROOT="${OUT_ROOT:-paper/research/analyses/last2_readmission_notesrag_lrlogits_500_gpt55}"
PROMPTS="${OUT_ROOT}/prompts/prompts_test500.jsonl"
RAW_DIR="${OUT_ROOT}/raw"
mkdir -p "${RAW_DIR}"

NSHARDS=10
N=500
SHARD="${SLURM_ARRAY_TASK_ID}"
PER_SHARD=$(( N / NSHARDS ))
START=$(( SHARD * PER_SHARD ))
END=$(( START + PER_SHARD ))
if [[ "${SHARD}" -eq $((NSHARDS - 1)) ]]; then
  END="${N}"
fi

source /path/to/workspace/aki_data_processing/codex_cli/activate_codex.sh
NEW_CODEX_BIN=$(ls -d <LOCAL_HOME>/.vscode-server/extensions/openai.chatgpt-*/bin/linux-x86_64/codex 2>/dev/null | sort -V | tail -1)
if [[ -x "${NEW_CODEX_BIN}" ]]; then
  export PATH="$(dirname "${NEW_CODEX_BIN}"):${PATH}"
fi

/path/to/workspace/aki_data_processing/emnlp_rag_gemma_qwen35/bin/python \
  code/EHR_RAG_upload3/run_codex_row_inference.py \
  --prompts "${PROMPTS}" \
  --raw "${RAW_DIR}/raw_shard${SHARD}_of${NSHARDS}_${START}_${END}.jsonl" \
  --model gpt-5.5 \
  --delay 1.0 \
  --start-idx "${START}" \
  --end-idx "${END}"
