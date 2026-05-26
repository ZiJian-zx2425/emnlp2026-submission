#!/bin/bash
#SBATCH --job-name=docver_v2
#SBATCH --output=/path/to/project/logs/%x_%A_%a.out
#SBATCH --error=/path/to/project/logs/%x_%A_%a.err
#SBATCH --partition=hpg-default
#SBATCH --array=0-9
#SBATCH --cpus-per-task=2
#SBATCH --mem=8gb
#SBATCH --time=06:00:00
#SBATCH --account=ACCOUNT_NAME
#SBATCH --qos=QOS_NAME
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-/path/to/workspace/.conda/envs/akienv/bin/python3.13}"
ROOT="/path/to/project"
cd "${ROOT}"
mkdir -p "${ROOT}/logs" "${ROOT}/paper/research/analyses/readmission_doc_verifier_v2/raw"
"${PYTHON_BIN}" code/EHR_RAG_upload3/build_readmission_doc_verifier_v2.py \
  --num-shards 10 \
  --shard-index "${SLURM_ARRAY_TASK_ID}" \
  --model gpt-5.5
