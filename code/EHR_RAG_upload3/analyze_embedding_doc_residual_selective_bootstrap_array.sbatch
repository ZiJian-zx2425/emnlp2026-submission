#!/usr/bin/env bash
#SBATCH --job-name=embdoc_boot
#SBATCH --output=/path/to/project/logs/%x_%A_%a.out
#SBATCH --error=/path/to/project/logs/%x_%A_%a.err
#SBATCH --partition=hpg-default
#SBATCH --account=ACCOUNT_NAME
#SBATCH --qos=QOS_NAME
#SBATCH --array=0-7
#SBATCH --cpus-per-task=2
#SBATCH --mem=8gb
#SBATCH --time=00:30:00
set -euo pipefail

ROOT="/path/to/project"
PY="/path/to/workspace/.conda/envs/akienv/bin/python3.13"
OUT_DIR="${OUT_DIR:-${ROOT}/paper/research/analyses/readmission_embedding_doc_prob_500/residual_selective_analysis_split5000}"
N_SHARDS="${N_SHARDS:-8}"
N_BOOTSTRAP="${N_BOOTSTRAP:-5000}"

cd "${ROOT}"
"${PY}" code/EHR_RAG_upload3/analyze_embedding_doc_residual_selective.py \
  --out-dir "${OUT_DIR}" \
  --n-bootstrap "${N_BOOTSTRAP}" \
  --bootstrap-only \
  --bootstrap-num-shards "${N_SHARDS}" \
  --bootstrap-shard-index "${SLURM_ARRAY_TASK_ID}"
