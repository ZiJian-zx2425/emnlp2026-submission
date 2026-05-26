#!/usr/bin/env bash
#SBATCH --job-name=l0_side_sim
#SBATCH --output=/path/to/project/logs/%x_%j.out
#SBATCH --error=/path/to/project/logs/%x_%j.err
#SBATCH --partition=hpg-default
#SBATCH --cpus-per-task=4
#SBATCH --mem=32gb
#SBATCH --time=01:00:00
#SBATCH --account=ACCOUNT_NAME
#SBATCH --qos=QOS_NAME
set -euo pipefail

cd /path/to/project
mkdir -p logs

/path/to/workspace/.conda/envs/akienv/bin/python3.13 \
  code/EHR_RAG_upload3/analyze_l0_clmbr_side_similarity.py
