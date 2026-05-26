#!/usr/bin/env bash
#SBATCH --job-name=eval_task_def
#SBATCH --output=/path/to/project/logs/%x_%j.out
#SBATCH --error=/path/to/project/logs/%x_%j.err
#SBATCH --partition=hpg-default
#SBATCH --account=ACCOUNT_NAME
#SBATCH --qos=QOS_NAME
#SBATCH --cpus-per-task=2
#SBATCH --mem=8gb
#SBATCH --time=00:20:00
set -euo pipefail

OUT_ROOT="${OUT_ROOT:?Set OUT_ROOT}"

cd /path/to/project
/path/to/workspace/.conda/envs/akienv/bin/python3.13 \
  code/EHR_RAG_upload3/eval_task_defer.py \
  --root "${OUT_ROOT}"
