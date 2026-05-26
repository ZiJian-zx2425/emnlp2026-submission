#!/usr/bin/env bash
#SBATCH --job-name=admv4_mpd_lr
#SBATCH --output=/path/to/project/logs/%x_%A_%a.out
#SBATCH --error=/path/to/project/logs/%x_%A_%a.err
#SBATCH --partition=hpg-default
#SBATCH --account=ACCOUNT_NAME
#SBATCH --qos=QOS_NAME
#SBATCH --cpus-per-task=4
#SBATCH --mem=96gb
#SBATCH --time=12:00:00
#SBATCH --array=0-5

set -euo pipefail

cd /path/to/project
mkdir -p logs paper/research/analyses/admissionv4_mortality_postdischarge_lr_variants

/path/to/workspace/.conda/envs/akienv/bin/python3.13 \
  code/EHR_RAG_upload3/train_admissionv4_readmission_lr_variants.py \
  --array-index "${SLURM_ARRAY_TASK_ID}" \
  --task MortalityNextAdmission \
  --out-root paper/research/analyses/admissionv4_mortality_postdischarge_lr_variants \
  --n-jobs "${SLURM_CPUS_PER_TASK:-4}"
