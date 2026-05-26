#!/usr/bin/env bash
#SBATCH --job-name=admv4_l2bal
#SBATCH --output=/path/to/project/logs/%x_%A_%a.out
#SBATCH --error=/path/to/project/logs/%x_%A_%a.err
#SBATCH --partition=hpg-default
#SBATCH --account=ACCOUNT_NAME
#SBATCH --qos=QOS_NAME
#SBATCH --cpus-per-task=4
#SBATCH --mem=96gb
#SBATCH --time=12:00:00
#SBATCH --array=0-1

set -euo pipefail

cd /path/to/project
mkdir -p logs

if [[ "${SLURM_ARRAY_TASK_ID}" == "0" ]]; then
  TASK="Readmission30d"
  OUT_ROOT="paper/research/analyses/admissionv4_readmission_lr_variants"
else
  TASK="MortalityNextAdmission"
  OUT_ROOT="paper/research/analyses/admissionv4_mortality_postdischarge_lr_variants"
fi

/path/to/workspace/.conda/envs/akienv/bin/python3.13 \
  code/EHR_RAG_upload3/train_admissionv4_readmission_lr_variants.py \
  --variant l2_lbfgs_balanced_C1 \
  --task "${TASK}" \
  --out-root "${OUT_ROOT}" \
  --n-jobs "${SLURM_CPUS_PER_TASK:-4}"
