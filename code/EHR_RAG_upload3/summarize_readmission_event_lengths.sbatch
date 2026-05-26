#!/bin/bash
#SBATCH --job-name=readm_event_len
#SBATCH --output=/path/to/project/logs/%x_%j.out
#SBATCH --error=/path/to/project/logs/%x_%j.err
#SBATCH --partition=hpg-default
#SBATCH --cpus-per-task=4
#SBATCH --mem=32gb
#SBATCH --time=01:00:00
#SBATCH --account=ACCOUNT_NAME
#SBATCH --qos=QOS_NAME
set -euo pipefail

module load conda
conda activate /path/to/workspace/aki_data_processing/conda25

PYTHON_BIN="${PYTHON_BIN:-/path/to/workspace/aki_data_processing/conda25/bin/python}"
CODE3="/path/to/project/code/EHR_RAG_upload3"

"${PYTHON_BIN}" "${CODE3}/summarize_readmission_event_lengths.py" \
  --count-tokenizable
