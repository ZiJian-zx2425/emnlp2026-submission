#!/bin/bash
#SBATCH --partition=hpg-b200
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=100gb
#SBATCH --time=14:00:00
#SBATCH --output=/path/to/project/logs/%x_%j.out
#SBATCH --error=/path/to/project/logs/%x_%j.err
set -euo pipefail
PYTHON_BIN="${PYTHON_BIN:-/path/to/workspace/aki_data_processing/emnlp_rag/bin/python}"
CODE3="/path/to/project/code/EHR_RAG_upload3"
RUN_DIR="${RUN_DIR:?Must set RUN_DIR}"
WINDOW_ROOT="/path/to/project/results_all/${RUN_DIR}"
INPUT_JSONL="${WINDOW_ROOT}/dataset_all.jsonl"
${PYTHON_BIN} ${CODE3}/run_ehrshot_text_embedding_direct.py --input-jsonl "$INPUT_JSONL" --run-root "$WINDOW_ROOT/outcome_classical" --seed 42 --top-k 5
