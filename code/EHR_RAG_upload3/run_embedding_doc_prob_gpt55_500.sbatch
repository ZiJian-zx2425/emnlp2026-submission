#!/usr/bin/env bash
#SBATCH --job-name=embdoc_p500
#SBATCH --output=/path/to/project/logs/%x_%A_%a.out
#SBATCH --error=/path/to/project/logs/%x_%A_%a.err
#SBATCH --partition=hpg-default
#SBATCH --array=0-19
#SBATCH --cpus-per-task=2
#SBATCH --mem=8gb
#SBATCH --time=03:00:00
#SBATCH --account=ACCOUNT_NAME
#SBATCH --qos=QOS_NAME
set -euo pipefail

ROOT="/path/to/project"
PYTHON_BIN="/path/to/workspace/.conda/envs/akienv/bin/python3.13"
CODE3="${ROOT}/code/EHR_RAG_upload3"
OUT_ROOT="${OUT_ROOT:-${ROOT}/paper/research/analyses/readmission_embedding_doc_prob_500}"
MODEL="${MODEL:-gpt-5.5}"
export CODEX_HOME="${CODEX_HOME:-/path/to/workspace/codex_account2}"
export HOME="${CODEX_HOME}"

TASK_ID="${SLURM_ARRAY_TASK_ID}"
if [ "${TASK_ID}" -lt 10 ]; then
  MODE="doc_evidence_prob"
  SHARD="${TASK_ID}"
else
  MODE="doc_lr_anchor_prob"
  SHARD="$((TASK_ID - 10))"
fi

PROMPTS="${OUT_ROOT}/${MODE}/prompts/prompts_test500.jsonl"
RAW_DIR="${OUT_ROOT}/${MODE}/raw"
RAW="${RAW_DIR}/raw.shard_${SHARD}of10.jsonl"
RESULTS_DIR="${OUT_ROOT}/${MODE}/results"

START=$((SHARD * 50))
END=$((START + 50))

cd "${ROOT}"
mkdir -p "${RAW_DIR}" "${RESULTS_DIR}" "${ROOT}/logs"

source /path/to/workspace/aki_data_processing/codex_cli/activate_codex.sh
NEW_CODEX_BIN=$(ls -d <LOCAL_HOME>/.vscode-server/extensions/openai.chatgpt-*/bin/linux-x86_64/codex 2>/dev/null | sort -V | tail -1)
if [[ -x "${NEW_CODEX_BIN}" ]]; then
  export PATH="$(dirname "${NEW_CODEX_BIN}"):${PATH}"
fi

"${PYTHON_BIN}" "${CODE3}/run_codex_row_inference.py" \
  --prompts "${PROMPTS}" \
  --raw "${RAW}" \
  --model "${MODEL}" \
  --start-idx "${START}" \
  --end-idx "${END}" \
  --delay 1.0

"${PYTHON_BIN}" "${CODE3}/eval_embedding_doc_prob.py" \
  --raw-jsonl "${RAW}" \
  --prompts-jsonl "${PROMPTS}" \
  --out-csv "${RESULTS_DIR}/metrics.${MODE}.shard_${SHARD}of10.csv" \
  --method "${MODE}_gpt55_partial_shard_${SHARD}"
