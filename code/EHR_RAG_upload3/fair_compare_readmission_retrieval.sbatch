#!/bin/bash
#SBATCH --job-name=readm_fair_eval
#SBATCH --output=/path/to/project/logs/readm_fair_eval_%j.out
#SBATCH --error=/path/to/project/logs/readm_fair_eval_%j.err
#SBATCH --time=00:20:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --partition=hpg-default

set -euo pipefail

ROOT="/path/to/project"
PYTHON_BIN="/path/to/workspace/.conda/envs/akienv/bin/python3.13"

cd "${ROOT}"
mkdir -p "${ROOT}/logs"

"${PYTHON_BIN}" "${ROOT}/code/EHR_RAG_upload3/fair_compare_readmission_retrieval.py"
