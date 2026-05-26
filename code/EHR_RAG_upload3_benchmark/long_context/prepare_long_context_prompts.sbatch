#!/usr/bin/env bash
#SBATCH --job-name=longctx_prep
#SBATCH --output=/path/to/project/logs/%x_%j.out
#SBATCH --error=/path/to/project/logs/%x_%j.err
#SBATCH --partition=hpg-default
#SBATCH --account=ACCOUNT_NAME
#SBATCH --qos=QOS_NAME
#SBATCH --cpus-per-task=2
#SBATCH --mem=16gb
#SBATCH --time=01:00:00

set -euo pipefail

ROOT="/path/to/project"
PY="/path/to/workspace/.conda/envs/akienv/bin/python3.13"
TASK_KEY="${TASK_KEY:?Set TASK_KEY=readmission30|mortality30}"

cd "${ROOT}"
mkdir -p logs final_result/benchmark/long_context

"${PY}" code/EHR_RAG_upload3_benchmark/long_context/prepare_long_context_prompts.py \
  --task-key "${TASK_KEY}"
