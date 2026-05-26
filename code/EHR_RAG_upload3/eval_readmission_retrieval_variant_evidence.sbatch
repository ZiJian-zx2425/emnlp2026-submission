#!/usr/bin/env bash
#SBATCH --job-name=eval_rv
#SBATCH --output=/path/to/project/logs/%x_%j.out
#SBATCH --error=/path/to/project/logs/%x_%j.err
#SBATCH --partition=hpg-default
#SBATCH --account=ACCOUNT_NAME
#SBATCH --qos=QOS_NAME
#SBATCH --exclude=c0706a-s1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8gb
#SBATCH --time=00:45:00
set -euo pipefail

ROOT="/path/to/project"
OUT_ROOT="${OUT_ROOT:-${ROOT}/paper/research/analyses/readmission_retrieval_variant_evidence_500}"

cd "${ROOT}"
/path/to/workspace/aki_data_processing/conda25/bin/python \
  code/EHR_RAG_upload3/eval_readmission_retrieval_variant_evidence.py \
  --root "${OUT_ROOT}" \
  --n-bootstrap 5000
