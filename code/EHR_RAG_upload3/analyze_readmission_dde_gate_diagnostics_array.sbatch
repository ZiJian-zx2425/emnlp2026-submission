#!/usr/bin/env bash
#SBATCH --job-name=dde_gate_arr
#SBATCH --output=/path/to/project/logs/%x_%A_%a.out
#SBATCH --error=/path/to/project/logs/%x_%A_%a.err
#SBATCH --partition=hpg-default
#SBATCH --account=ACCOUNT_NAME
#SBATCH --qos=QOS_NAME
#SBATCH --array=0-3
#SBATCH --cpus-per-task=2
#SBATCH --mem=4gb
#SBATCH --time=00:10:00
set -euo pipefail

cd /path/to/project
/path/to/workspace/.conda/envs/akienv/bin/python3.13 \
  code/EHR_RAG_upload3/analyze_readmission_dde_gate_diagnostics.py \
  --n-bootstrap "${N_BOOTSTRAP:-2000}" \
  --num-shards "${N_SHARDS:-4}" \
  --shard-index "${SLURM_ARRAY_TASK_ID}"
