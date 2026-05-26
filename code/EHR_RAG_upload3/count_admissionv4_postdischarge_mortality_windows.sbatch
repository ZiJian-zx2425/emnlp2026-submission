#!/usr/bin/env bash
#SBATCH --job-name=mpd_window
#SBATCH --output=/path/to/project/logs/%x_%A.out
#SBATCH --error=/path/to/project/logs/%x_%A.err
#SBATCH --partition=hpg-default
#SBATCH --account=ACCOUNT_NAME
#SBATCH --qos=QOS_NAME
#SBATCH --cpus-per-task=1
#SBATCH --mem=16gb
#SBATCH --time=02:00:00

set -euo pipefail

cd /path/to/project
mkdir -p logs paper/research/analyses/admissionv4_mortality_postdischarge_label_audit

/path/to/workspace/.conda/envs/akienv/bin/python3.13 \
  code/EHR_RAG_upload3/count_admissionv4_postdischarge_mortality_windows.py
