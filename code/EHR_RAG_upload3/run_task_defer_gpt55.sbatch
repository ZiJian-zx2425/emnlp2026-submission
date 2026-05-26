#!/usr/bin/env bash
#SBATCH --job-name=task_defer
#SBATCH --output=/path/to/project/logs/%x_%A_%a.out
#SBATCH --error=/path/to/project/logs/%x_%A_%a.err
#SBATCH --partition=hpg-default
#SBATCH --account=ACCOUNT_NAME
#SBATCH --qos=QOS_NAME
#SBATCH --array=0-9
#SBATCH --cpus-per-task=2
#SBATCH --mem=8gb
#SBATCH --time=03:00:00
set -euo pipefail

ROOT="/path/to/project"
PY="/path/to/workspace/.conda/envs/akienv/bin/python3.13"
CODE3="${ROOT}/code/EHR_RAG_upload3"
OUT_ROOT="${OUT_ROOT:?Set OUT_ROOT}"
MODEL="${MODEL:-gpt-5.5}"
SHARD_SIZE="${SHARD_SIZE:-50}"
N_SHARDS="${N_SHARDS:-10}"
export CODEX_HOME="${CODEX_HOME:-/path/to/workspace/codex_account2}"
export HOME="${CODEX_HOME}"
SHARD="${SLURM_ARRAY_TASK_ID}"
START=$((SHARD * SHARD_SIZE))
END=$((START + SHARD_SIZE))

cd "${ROOT}"
mkdir -p "${OUT_ROOT}/raw" "${ROOT}/logs"
source /path/to/workspace/aki_data_processing/codex_cli/activate_codex.sh
NEW_CODEX_BIN=$(ls -d <LOCAL_HOME>/.vscode-server/extensions/openai.chatgpt-*/bin/linux-x86_64/codex 2>/dev/null | sort -V | tail -1)
if [[ -x "${NEW_CODEX_BIN}" ]]; then
  export PATH="$(dirname "${NEW_CODEX_BIN}"):${PATH}"
fi

"${PY}" "${CODE3}/run_codex_defer_row_inference.py" \
  --prompts "${OUT_ROOT}/prompts/prompts_test500.jsonl" \
  --raw "${OUT_ROOT}/raw/raw.shard_${SHARD}of${N_SHARDS}.jsonl" \
  --model "${MODEL}" \
  --start-idx "${START}" \
  --end-idx "${END}" \
  --delay 1.0
