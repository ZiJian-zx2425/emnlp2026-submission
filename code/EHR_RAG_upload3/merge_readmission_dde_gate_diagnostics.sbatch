#!/usr/bin/env bash
#SBATCH --job-name=dde_gate_merge
#SBATCH --output=/path/to/project/logs/%x_%j.out
#SBATCH --error=/path/to/project/logs/%x_%j.err
#SBATCH --partition=hpg-default
#SBATCH --account=ACCOUNT_NAME
#SBATCH --qos=QOS_NAME
#SBATCH --cpus-per-task=1
#SBATCH --mem=2gb
#SBATCH --time=00:05:00
set -euo pipefail

cd /path/to/project
/path/to/workspace/.conda/envs/akienv/bin/python3.13 \
  code/EHR_RAG_upload3/merge_readmission_dde_gate_diagnostics.py \
  --num-shards "${N_SHARDS:-4}"
