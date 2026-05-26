#!/usr/bin/env bash
#SBATCH --job-name=embdoc_merge
#SBATCH --output=/path/to/project/logs/%x_%j.out
#SBATCH --error=/path/to/project/logs/%x_%j.err
#SBATCH --partition=hpg-default
#SBATCH --account=ACCOUNT_NAME
#SBATCH --qos=QOS_NAME
#SBATCH --cpus-per-task=1
#SBATCH --mem=2gb
#SBATCH --time=00:05:00
set -euo pipefail

ROOT="/path/to/project"
PY="/path/to/workspace/.conda/envs/akienv/bin/python3.13"
OUT_DIR="${OUT_DIR:-${ROOT}/paper/research/analyses/readmission_embedding_doc_prob_500/residual_selective_analysis_split5000}"
N_SHARDS="${N_SHARDS:-8}"

cd "${ROOT}"
"${PY}" code/EHR_RAG_upload3/merge_embedding_doc_residual_bootstrap.py \
  --out-dir "${OUT_DIR}" \
  --num-shards "${N_SHARDS}"
