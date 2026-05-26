#!/usr/bin/env bash
#SBATCH --job-name=admv4_mortpd_b
#SBATCH --output=/path/to/project/logs/%x_%A_%a.out
#SBATCH --error=/path/to/project/logs/%x_%A_%a.err
#SBATCH --partition=hpg-default
#SBATCH --account=ACCOUNT_NAME
#SBATCH --qos=QOS_NAME
#SBATCH --cpus-per-task=1
#SBATCH --mem=32gb
#SBATCH --time=04:00:00
#SBATCH --array=0-3

set -euo pipefail

cd /path/to/project
mkdir -p logs paper/research/analyses/admissionv4_mortality_postdischarge_label_audit

BATCHES=(batch_20_29 batch_30_39 batch_40_49 batch_50_59)
BATCH="${BATCHES[${SLURM_ARRAY_TASK_ID}]}"

/path/to/workspace/.conda/envs/akienv/bin/python3.13 \
  code/EHR_RAG_upload3/relabel_admissionv4_mortality_postdischarge_v22.py \
  --batches "${BATCH}"
