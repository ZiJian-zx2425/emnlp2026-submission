#!/usr/bin/env bash
#SBATCH --job-name=ev_w
#SBATCH --output=/path/to/project/logs/%x_%A_%a.out
#SBATCH --error=/path/to/project/logs/%x_%A_%a.err
#SBATCH --partition=hpg-default
#SBATCH --account=ACCOUNT_NAME
#SBATCH --qos=QOS_NAME
#SBATCH --exclude=c0706a-s1,c0706a-s2,c0706a-s9,c0706a-s10,c0706a-s12,c0706a-s13,c0706a-s20
#SBATCH --array=0-19
#SBATCH --cpus-per-task=2
#SBATCH --mem=8gb
#SBATCH --time=03:00:00
set -euo pipefail

ROOT="/path/to/project"
PY="/path/to/workspace/.conda/envs/akienv/bin/python3.13"
CODE3="${ROOT}/code/EHR_RAG_upload3"
OUT_ROOT="${OUT_ROOT:-${ROOT}/paper/research/analyses/readmission_evidence_weight_500}"
MODEL="${MODEL:-gpt-5.5}"
SHARED_CODEX_HOME="${CODEX_HOME:-/path/to/workspace/codex_account2}"
LOCAL_BASE="${SLURM_TMPDIR:-/tmp}/${USER}/codex_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
mkdir -p "${LOCAL_BASE}"
cp -a "${SHARED_CODEX_HOME}/." "${LOCAL_BASE}/"
export CODEX_HOME="${LOCAL_BASE}"
export HOME="${LOCAL_BASE}"
trap 'rm -rf "${LOCAL_BASE}"' EXIT
TASK_ID="${SLURM_ARRAY_TASK_ID}"
ARM="A"
LOCAL_SHARD="${TASK_ID}"
if [[ "${TASK_ID}" -ge 10 ]]; then
  ARM="B"
  LOCAL_SHARD=$((TASK_ID - 10))
fi
START=$((LOCAL_SHARD * 50))
END=$((START + 50))

cd "${ROOT}"
mkdir -p "${OUT_ROOT}/raw" "${ROOT}/logs"
source /path/to/workspace/aki_data_processing/codex_cli/activate_codex.sh
NEW_CODEX_BIN=$(ls -d <LOCAL_HOME>/.vscode-server/extensions/openai.chatgpt-*/bin/linux-x86_64/codex 2>/dev/null | sort -V | tail -1)
if [[ -x "${NEW_CODEX_BIN}" ]]; then
  export PATH="$(dirname "${NEW_CODEX_BIN}"):${PATH}"
fi

"${PY}" "${CODE3}/run_codex_evidence_weight_row_inference.py" \
  --prompts "${OUT_ROOT}/prompts/arm_${ARM}_prompts_test500.jsonl" \
  --raw "${OUT_ROOT}/raw/arm_${ARM}.raw.shard_${LOCAL_SHARD}of10.jsonl" \
  --model "${MODEL}" \
  --start-idx "${START}" \
  --end-idx "${END}" \
  --delay 1.0
