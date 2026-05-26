#!/usr/bin/env bash
#SBATCH --job-name=admv4_mort_pd
#SBATCH --output=/path/to/project/logs/%x_%A.out
#SBATCH --error=/path/to/project/logs/%x_%A.err
#SBATCH --partition=hpg-default
#SBATCH --account=ACCOUNT_NAME
#SBATCH --qos=QOS_NAME
#SBATCH --cpus-per-task=2
#SBATCH --mem=64gb
#SBATCH --time=04:00:00

set -euo pipefail

cd /path/to/project
mkdir -p logs paper/research/analyses/admissionv4_mortality_postdischarge_label_audit

/path/to/workspace/.conda/envs/akienv/bin/python3.13 \
  code/EHR_RAG_upload3/relabel_admissionv4_mortality_postdischarge_v22.py
