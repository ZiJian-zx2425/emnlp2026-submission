#!/usr/bin/env bash
#SBATCH --job-name=prep_readm_def
#SBATCH --output=/path/to/project/logs/%x_%j.out
#SBATCH --error=/path/to/project/logs/%x_%j.err
#SBATCH --partition=hpg-default
#SBATCH --account=ACCOUNT_NAME
#SBATCH --qos=QOS_NAME
#SBATCH --cpus-per-task=4
#SBATCH --mem=48gb
#SBATCH --time=01:00:00
set -euo pipefail
cd /path/to/project
/path/to/workspace/.conda/envs/akienv/bin/python3.13 \
  code/EHR_RAG_upload3/build_readmission_defer_prompts.py \
  --out-root paper/research/analyses/readmission_defer_500
