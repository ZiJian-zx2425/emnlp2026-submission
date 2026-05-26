#!/usr/bin/env bash
#SBATCH --job-name=embdoc_resid_sel
#SBATCH --output=/path/to/project/logs/%x_%j.out
#SBATCH --error=/path/to/project/logs/%x_%j.err
#SBATCH --partition=hpg-default
#SBATCH --account=ACCOUNT_NAME
#SBATCH --qos=QOS_NAME
#SBATCH --cpus-per-task=2
#SBATCH --mem=8gb
#SBATCH --time=01:00:00
set -euo pipefail

ROOT="/path/to/project"
PY="/path/to/workspace/.conda/envs/akienv/bin/python3.13"

cd "${ROOT}"
"${PY}" code/EHR_RAG_upload3/analyze_embedding_doc_residual_selective.py \
  --n-bootstrap "${N_BOOTSTRAP:-5000}"
