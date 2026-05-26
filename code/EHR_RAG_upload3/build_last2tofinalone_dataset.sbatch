#!/bin/bash
#SBATCH --job-name=last2final
#SBATCH --output=/path/to/project/logs/last2final_%j.out
#SBATCH --error=/path/to/project/logs/last2final_%j.err
#SBATCH --partition=hpg-default
#SBATCH --time=04:00:00
#SBATCH --mem=24G
#SBATCH --cpus-per-task=2
#SBATCH --account=ACCOUNT_NAME
#SBATCH --qos=QOS_NAME

set -euo pipefail

cd /path/to/project
mkdir -p logs

/path/to/workspace/.conda/envs/akienv/bin/python3.13 \
  code/EHR_RAG_upload3/build_last2tofinalone_dataset.py \
  --source-root results_all/s1_ehrshot \
  --out-root results_all/EMNLP2026_final_dataset_admissionv2_last2tofinalone \
  --tasks Readmission30d MortalityNextAdmission
