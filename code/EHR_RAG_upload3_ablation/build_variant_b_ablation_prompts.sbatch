#!/usr/bin/env bash
#SBATCH --job-name=ablateB_prep
#SBATCH --output=/path/to/project/logs/%x_%j.out
#SBATCH --error=/path/to/project/logs/%x_%j.err
#SBATCH --partition=hpg-default
#SBATCH --account=ACCOUNT_NAME
#SBATCH --qos=QOS_NAME
#SBATCH --cpus-per-task=2
#SBATCH --mem=32gb
#SBATCH --time=02:00:00

set -euo pipefail

ROOT="/path/to/project"
PY="/path/to/workspace/.conda/envs/akienv/bin/python3.13"
TASK_KEY="${TASK_KEY:?Set TASK_KEY=readmission30|mortality30}"
OUT_DIR="${OUT_DIR:-}"
LIMIT="${LIMIT:-0}"
ABLATIONS="${ABLATIONS:-no_similar_patients similar_metadata_only no_clmbr_lr no_history_document}"

cd "${ROOT}"
mkdir -p logs final_result/ablation

CMD=(
  "${PY}" code/EHR_RAG_upload3_ablation/build_variant_b_ablation_prompts.py
  --task-key "${TASK_KEY}"
  --limit "${LIMIT}"
  --ablations ${ABLATIONS}
)
if [[ -n "${OUT_DIR}" ]]; then
  CMD+=(--out-dir "${OUT_DIR}")
fi

"${CMD[@]}"
