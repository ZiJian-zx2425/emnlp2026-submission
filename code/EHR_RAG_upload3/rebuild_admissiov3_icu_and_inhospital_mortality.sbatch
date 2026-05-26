#!/usr/bin/env bash
#SBATCH --job-name=admv3_icu_mort
#SBATCH --output=/path/to/project/logs/%x_%A_%a.out
#SBATCH --error=/path/to/project/logs/%x_%A_%a.err
#SBATCH --partition=hpg-default
#SBATCH --account=ACCOUNT_NAME
#SBATCH --qos=QOS_NAME
#SBATCH --cpus-per-task=2
#SBATCH --mem=64gb
#SBATCH --time=08:00:00
#SBATCH --array=0-9

set -euo pipefail

cd /path/to/project
mkdir -p logs results_all/s1_ehrshot_admissiov3

/path/to/workspace/.conda/envs/akienv/bin/python3.13 \
  code/EHR_RAG_upload3/rebuild_admissiov3_icu_and_inhospital_mortality.py \
  --array-index "${SLURM_ARRAY_TASK_ID}"
