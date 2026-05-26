#!/usr/bin/env bash
#SBATCH --job-name=diag_last2
#SBATCH --output=/path/to/project/logs/%x_%j.out
#SBATCH --error=/path/to/project/logs/%x_%j.err
#SBATCH --partition=hpg-default
#SBATCH --account=ACCOUNT_NAME
#SBATCH --qos=QOS_NAME
#SBATCH --cpus-per-task=2
#SBATCH --mem=12gb
#SBATCH --time=01:00:00

set -euo pipefail
cd /path/to/project
mkdir -p logs

/path/to/workspace/.conda/envs/akienv/bin/python3.13 \
  code/EHR_RAG_upload3/diagnose_last2tofinalone_labels.py
