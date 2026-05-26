#!/bin/bash
#SBATCH --partition=hpg-b200
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=100gb
#SBATCH --time=00:30:00
#SBATCH --output=/path/to/project/logs/%x_%j.out
#SBATCH --error=/path/to/project/logs/%x_%j.err
set -euo pipefail
PYTHON_BIN="/path/to/workspace/aki_data_processing/emnlp_rag_gemma_qwen35/bin/python"
CODE3="/path/to/project/code/EHR_RAG_upload3"
OUT_JSON="/path/to/project/results_all/debug_gemma4_thinking/thinking_test.json"
${PYTHON_BIN} ${CODE3}/test_gemma4_thinking.py --out-json "$OUT_JSON"
