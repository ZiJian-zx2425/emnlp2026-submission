#!/usr/bin/env bash
#SBATCH --job-name=rv_fin_a1
#SBATCH --output=/path/to/project/logs/%x_%A_%a.out
#SBATCH --error=/path/to/project/logs/%x_%A_%a.err
#SBATCH --partition=hpg-default
#SBATCH --account=ACCOUNT_NAME
#SBATCH --qos=QOS_NAME
#SBATCH --exclude=c0706a-s1,c0706a-s2,c0706a-s9,c0706a-s10,c0706a-s12,c0706a-s13,c0706a-s20
#SBATCH --array=0-9%2
#SBATCH --cpus-per-task=2
#SBATCH --mem=8gb
#SBATCH --time=03:00:00
set -euo pipefail

ROOT="/path/to/project"
PY="/path/to/workspace/.conda/envs/akienv/bin/python3.13"
CODE3="${ROOT}/code/EHR_RAG_upload3"
OUT_ROOT="${OUT_ROOT:-${ROOT}/paper/research/analyses/readmission_retrieval_variant_evidence_500}"
MODEL="${MODEL:-gpt-5.5}"
VARIANT="${VARIANT:?Set VARIANT to one of: logit_calibrated, contrastive_pair, llm_select_top20, similar_plus_anti}"
CODEX_ACCOUNT_HOME="${CODEX_ACCOUNT_HOME:-/path/to/workspace/codex_account1}"

case "${VARIANT}" in
  logit_calibrated|contrastive_pair|llm_select_top20|similar_plus_anti) ;;
  *) echo "Invalid VARIANT=${VARIANT}" >&2; exit 2 ;;
esac

SHARED_CODEX_HOME="${CODEX_ACCOUNT_HOME}"
LOCAL_BASE="${SLURM_TMPDIR:-/tmp}/${USER}/codex_a1_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
mkdir -p "${LOCAL_BASE}"
cp -a "${SHARED_CODEX_HOME}/." "${LOCAL_BASE}/"
export CODEX_HOME="${LOCAL_BASE}"
export HOME="${LOCAL_BASE}"
trap 'rm -rf "${LOCAL_BASE}"' EXIT

LOCAL_SHARD="${SLURM_ARRAY_TASK_ID}"
START=$((LOCAL_SHARD * 50))
END=$((START + 50))

cd "${ROOT}"
mkdir -p "${OUT_ROOT}/raw/final/${VARIANT}" "${ROOT}/logs"
source /path/to/workspace/aki_data_processing/codex_cli/activate_codex.sh
NEW_CODEX_BIN=$(ls -d <LOCAL_HOME>/.vscode-server/extensions/openai.chatgpt-*/bin/linux-x86_64/codex 2>/dev/null | sort -V | tail -1)
if [[ -x "${NEW_CODEX_BIN}" ]]; then
  export PATH="$(dirname "${NEW_CODEX_BIN}"):${PATH}"
fi

"${PY}" "${CODE3}/run_codex_evidence_weight_row_inference.py" \
  --prompts "${OUT_ROOT}/prompts/${VARIANT}.final_prompts_test500.jsonl" \
  --raw "${OUT_ROOT}/raw/final/${VARIANT}/${VARIANT}.final.raw.shard_${LOCAL_SHARD}of10.jsonl" \
  --model "${MODEL}" \
  --start-idx "${START}" \
  --end-idx "${END}" \
  --delay 1.0
