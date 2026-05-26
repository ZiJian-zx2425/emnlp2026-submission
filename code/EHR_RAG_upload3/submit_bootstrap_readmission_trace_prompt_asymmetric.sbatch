#!/bin/bash
#SBATCH --job-name=boot_asym
#SBATCH --output=/path/to/project/logs/%x_%j.out
#SBATCH --error=/path/to/project/logs/%x_%j.err
#SBATCH --partition=hpg-default
#SBATCH --cpus-per-task=2
#SBATCH --mem=8gb
#SBATCH --time=00:30:00
#SBATCH --account=ACCOUNT_NAME
#SBATCH --qos=QOS_NAME
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-/path/to/workspace/.conda/envs/akienv/bin/python3.13}"
ROOT="/path/to/project"
cd "${ROOT}"
mkdir -p "${ROOT}/logs"
"${PYTHON_BIN}" code/EHR_RAG_upload3/bootstrap_readmission_trace_prompt_asymmetric.py
