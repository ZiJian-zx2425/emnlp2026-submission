#!/usr/bin/env bash
#SBATCH --job-name=afterconv_gpt55
#SBATCH --output=/path/to/project/logs/%x_%A_%a.out
#SBATCH --error=/path/to/project/logs/%x_%A_%a.err
#SBATCH --partition=hpg-default
#SBATCH --account=ACCOUNT_NAME
#SBATCH --qos=QOS_NAME
#SBATCH --array=0-49%10
#SBATCH --cpus-per-task=2
#SBATCH --mem=8gb
#SBATCH --time=02:00:00

set -euo pipefail

ROOT="/path/to/project"
PY="/path/to/workspace/.conda/envs/akienv/bin/python3.13"
CODE3="${ROOT}/code/EHR_RAG_upload3"
OUT_ROOT="${OUT_ROOT:-${ROOT}/final_result_afterconversation/readmission_step1}"
MODEL="${MODEL:-gpt-5.5}"
VARIANT="${VARIANT:-A}"
BATCH_SIZE="${BATCH_SIZE:-10}"
NSHARDS="${NSHARDS:-50}"
SHARED_CODEX_HOME="${CODEX_HOME:-/path/to/workspace/codex_account1}"
LOCAL_BASE="${SLURM_TMPDIR:-/tmp}/${USER}/codex_afterconv_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}"

if [[ "${VARIANT}" != "A" && "${VARIANT}" != "B" ]]; then
  echo "VARIANT must be A or B, got ${VARIANT}" >&2
  exit 2
fi

mkdir -p "${LOCAL_BASE}" "${OUT_ROOT}/raw_variant_a" "${OUT_ROOT}/raw_variant_b" "${ROOT}/logs"
cp -a "${SHARED_CODEX_HOME}/." "${LOCAL_BASE}/"
export CODEX_HOME="${LOCAL_BASE}"
export HOME="${LOCAL_BASE}"
trap 'rm -rf "${LOCAL_BASE}"' EXIT

LOCAL_SHARD="${SLURM_ARRAY_TASK_ID}"
PROMPTS="${OUT_ROOT}/prompts_variant_a.jsonl"
RAW_DIR="${OUT_ROOT}/raw_variant_a"
if [[ "${VARIANT}" == "B" ]]; then
  PROMPTS="${OUT_ROOT}/prompts_variant_b.jsonl"
  RAW_DIR="${OUT_ROOT}/raw_variant_b"
fi
START=$((LOCAL_SHARD * BATCH_SIZE))
END=$((START + BATCH_SIZE))
RAW="${RAW_DIR}/raw.shard_${LOCAL_SHARD}of${NSHARDS}.jsonl"

cd "${ROOT}"
source /path/to/workspace/aki_data_processing/codex_cli/activate_codex.sh
NEW_CODEX_BIN=$(ls -d <LOCAL_HOME>/.vscode-server/extensions/openai.chatgpt-*/bin/linux-x86_64/codex 2>/dev/null | sort -V | tail -1)
if [[ -x "${NEW_CODEX_BIN}" ]]; then
  export PATH="$(dirname "${NEW_CODEX_BIN}"):${PATH}"
fi

"${PY}" "${CODE3}/run_afterconversation_codex_row_inference.py" \
  --prompts "${PROMPTS}" \
  --raw "${RAW}" \
  --variant "${VARIANT}" \
  --model "${MODEL}" \
  --start-idx "${START}" \
  --end-idx "${END}" \
  --timeout 360 \
  --max-retries 2 \
  --delay 1.0
