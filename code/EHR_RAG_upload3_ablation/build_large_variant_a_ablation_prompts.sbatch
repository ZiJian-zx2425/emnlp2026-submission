#!/usr/bin/env bash
#SBATCH --job-name=largeA_prep
#SBATCH --output=/path/to/project/logs/%x_%j.out
#SBATCH --error=/path/to/project/logs/%x_%j.err
#SBATCH --partition=hpg-default
#SBATCH --account=ACCOUNT_NAME
#SBATCH --qos=QOS_NAME
#SBATCH --cpus-per-task=2
#SBATCH --mem=16gb
#SBATCH --time=02:00:00

set -euo pipefail

ROOT="/path/to/project"
PY="/path/to/workspace/.conda/envs/akienv/bin/python3.13"
TASK_KEY="${TASK_KEY:?Set TASK_KEY=readmission30_2000|mortality30_2000plus}"
ABLATION="${ABLATION:?Set ABLATION}"
LIMIT="${LIMIT:-0}"
SEED="${SEED:-2026052101}"

cd "${ROOT}"
mkdir -p logs final_result/ablation_large

"${PY}" code/EHR_RAG_upload3_ablation/build_large_variant_a_ablation_prompts.py \
  --task-key "${TASK_KEY}" \
  --ablation "${ABLATION}" \
  --limit "${LIMIT}" \
  --seed "${SEED}"
