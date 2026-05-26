#!/usr/bin/env bash
#SBATCH --job-name=prep_task_def
#SBATCH --output=/path/to/project/logs/%x_%j.out
#SBATCH --error=/path/to/project/logs/%x_%j.err
#SBATCH --partition=hpg-default
#SBATCH --account=ACCOUNT_NAME
#SBATCH --qos=QOS_NAME
#SBATCH --cpus-per-task=4
#SBATCH --mem=48gb
#SBATCH --time=01:30:00
set -euo pipefail

TASK="${TASK:?Set TASK}"
DATASET="${DATASET:?Set DATASET}"
OUT_ROOT="${OUT_ROOT:?Set OUT_ROOT}"
LR_CACHE="${LR_CACHE:?Set LR_CACHE}"
N_TEST="${N_TEST:-500}"

cd /path/to/project
mkdir -p logs
/path/to/workspace/.conda/envs/akienv/bin/python3.13 \
  code/EHR_RAG_upload3/build_task_defer_prompts.py \
  --task "${TASK}" \
  --dataset "${DATASET}" \
  --lr-cache "${LR_CACHE}" \
  --out-root "${OUT_ROOT}" \
  --n-test "${N_TEST}"
