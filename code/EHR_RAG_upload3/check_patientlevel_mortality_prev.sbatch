#!/bin/bash
#SBATCH --job-name=check_pl_mortprev
#SBATCH --output=/path/to/project/logs/%x_%j.out
#SBATCH --error=/path/to/project/logs/%x_%j.err
#SBATCH --partition=hpg-default
#SBATCH --cpus-per-task=2
#SBATCH --mem=32gb
#SBATCH --time=00:30:00
#SBATCH --account=ACCOUNT_NAME
#SBATCH --qos=QOS_NAME
set -euo pipefail

PYTHON_BIN="/path/to/workspace/aki_data_processing/emnlp_rag_gemma_qwen35/bin/python"
${PYTHON_BIN} /path/to/project/code/EHR_RAG_upload3/check_patientlevel_mortality_prev.py
echo ""
echo "✅ Done $(date)"
