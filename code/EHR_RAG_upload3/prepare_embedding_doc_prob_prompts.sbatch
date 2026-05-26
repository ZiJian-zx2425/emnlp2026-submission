#!/usr/bin/env bash
#SBATCH --job-name=prep_embdoc_r
#SBATCH --output=/path/to/project/logs/%x_%j.out
#SBATCH --error=/path/to/project/logs/%x_%j.err
#SBATCH --partition=hpg-default
#SBATCH --cpus-per-task=4
#SBATCH --mem=48gb
#SBATCH --time=01:00:00
#SBATCH --account=ACCOUNT_NAME
#SBATCH --qos=QOS_NAME
set -euo pipefail

cd /path/to/project
mkdir -p logs

/path/to/workspace/.conda/envs/akienv/bin/python3.13 \
  code/EHR_RAG_upload3/build_embedding_doc_prob_prompts.py \
  --task Readmission30d \
  --n-test 500 \
  --top-k "${TOP_K:-5}" \
  --out-root "${OUT_ROOT:-/path/to/project/paper/research/analyses/readmission_embedding_doc_prob_500}"
