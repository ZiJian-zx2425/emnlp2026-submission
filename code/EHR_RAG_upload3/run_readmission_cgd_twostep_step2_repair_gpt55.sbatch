#!/usr/bin/env bash
#SBATCH --job-name=cgd_s2_rep
#SBATCH --output=/path/to/project/logs/%x_%A_%a.out
#SBATCH --error=/path/to/project/logs/%x_%A_%a.err
#SBATCH --partition=hpg-default
#SBATCH --account=ACCOUNT_NAME
#SBATCH --qos=QOS_NAME
#SBATCH --array=0-4
#SBATCH --cpus-per-task=2
#SBATCH --mem=8gb
#SBATCH --time=01:30:00
set -euo pipefail

ROOT="/path/to/project"
PY="/path/to/workspace/aki_data_processing/conda25/bin/python"
CODE3="${ROOT}/code/EHR_RAG_upload3"
OUT_ROOT="${OUT_ROOT:-${ROOT}/paper/research/analyses/readmission_cgd_twostep_500}"
MODEL="${MODEL:-gpt-5.5}"
export CODEX_HOME="${CODEX_HOME:-/path/to/workspace/codex_account2}"
export HOME="${CODEX_HOME}"
SHARD="${SLURM_ARRAY_TASK_ID}"
START=$((SHARD * 20))
END=$((START + 20))

cd "${ROOT}"
mkdir -p "${OUT_ROOT}/raw" "${ROOT}/logs"
source /path/to/workspace/aki_data_processing/codex_cli/activate_codex.sh
NEW_CODEX_BIN=$(ls -d <LOCAL_HOME>/.vscode-server/extensions/openai.chatgpt-*/bin/linux-x86_64/codex 2>/dev/null | sort -V | tail -1)
if [[ -x "${NEW_CODEX_BIN}" ]]; then
  export PATH="$(dirname "${NEW_CODEX_BIN}"):${PATH}"
fi

"${PY}" "${CODE3}/run_codex_cgd_step2_row_inference.py" \
  --prompts "${OUT_ROOT}/prompts/step2_repair_prompts.jsonl" \
  --raw "${OUT_ROOT}/raw/step2.repair.raw.shard_${SHARD}of5.jsonl" \
  --model "${MODEL}" \
  --start-idx "${START}" \
  --end-idx "${END}" \
  --delay 1.0
