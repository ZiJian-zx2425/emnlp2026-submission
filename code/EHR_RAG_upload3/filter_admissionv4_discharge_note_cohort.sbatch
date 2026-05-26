#!/usr/bin/env bash
#SBATCH --job-name=admv4_note
#SBATCH --output=/path/to/project/logs/%x_%A_%a.out
#SBATCH --error=/path/to/project/logs/%x_%A_%a.err
#SBATCH --partition=hpg-default
#SBATCH --account=ACCOUNT_NAME
#SBATCH --qos=QOS_NAME
#SBATCH --time=04:00:00
#SBATCH --mem=32gb
#SBATCH --cpus-per-task=2
#SBATCH --array=0-9

set -euo pipefail

cd /path/to/project
mkdir -p logs results_all/s1_ehrshot_admissionv4

/path/to/workspace/.conda/envs/akienv/bin/python3.13 \
  code/EHR_RAG_upload3/filter_admissionv4_discharge_note_cohort.py \
  --array-index "${SLURM_ARRAY_TASK_ID}"
