#!/bin/bash
#SBATCH --job-name=sim_patient_quality
#SBATCH --output=/path/to/project/logs/%x_%j.out
#SBATCH --error=/path/to/project/logs/%x_%j.err
#SBATCH --partition=hpg-default
#SBATCH --cpus-per-task=4
#SBATCH --mem=96gb
#SBATCH --time=04:00:00
#SBATCH --account=ACCOUNT_NAME
#SBATCH --qos=QOS_NAME
set -euo pipefail

PYTHON_BIN="/path/to/workspace/aki_data_processing/emnlp_rag_gemma_qwen35/bin/python"
CODE3="/path/to/project/code/EHR_RAG_upload3"

TASKS="${TASKS:-Readmission30d ICUTransfer MortalityNextAdmission LongLengthOfStay}"

echo "===================================================================="
echo "Date:  $(date)"
echo "Host:  $(hostname)"
echo "Tasks: ${TASKS}"
echo "===================================================================="

"${PYTHON_BIN}" "${CODE3}/analyze_similar_patient_quality.py" \
  --tasks ${TASKS}

echo "Done $(date)"
