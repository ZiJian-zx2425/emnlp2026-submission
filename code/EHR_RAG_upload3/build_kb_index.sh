#!/bin/bash
#SBATCH --partition=hpg-milan
#SBATCH --cpus-per-task=4
#SBATCH --mem=16gb
#SBATCH --time=00:30:00
#SBATCH --output=/path/to/project/logs/%x_%j.out
#SBATCH --error=/path/to/project/logs/%x_%j.err
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-/path/to/workspace/aki_data_processing/emnlp_rag_gemma_qwen35/bin/python}"
CODE3="/path/to/project/code/EHR_RAG_upload3"
OUT_DIR="/path/to/project/results_all/kb_index_ramehr"
mkdir -p "$OUT_DIR"

${PYTHON_BIN} ${CODE3}/build_kb_index.py --output-dir "$OUT_DIR"
