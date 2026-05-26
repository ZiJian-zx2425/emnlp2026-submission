#!/bin/bash
#SBATCH --partition=hpg-b200
#SBATCH --cpus-per-task=2
#SBATCH --gres=gpu:1
#SBATCH --mem=4gb
#SBATCH --time=00:10:00
#SBATCH --output=/path/to/project/logs/%x_%j.out
#SBATCH --error=/path/to/project/logs/%x_%j.err
set -euo pipefail

PYTHON_BIN="/path/to/workspace/aki_data_processing/emnlp_rag_gemma_qwen35/bin/python"
export NCBI_API_KEY="REPLACE_WITH_NCBI_API_KEY"

${PYTHON_BIN} /path/to/project/code/EHR_RAG_upload3/test_pubmed_connectivity.py
