#!/bin/bash
#SBATCH --partition=hpg-turin
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=32gb
#SBATCH --time=12:00:00
#SBATCH --output=/path/to/project/logs/%x_%j.out
#SBATCH --error=/path/to/project/logs/%x_%j.err
set -euo pipefail
PYTHON_BIN="${PYTHON_BIN:-/path/to/workspace/aki_data_processing/emnlp_rag/bin/python}"
CODE3="/path/to/project/code/EHR_RAG_upload3"
RUN_DIR="${RUN_DIR:?Must set RUN_DIR}"
WINDOW_ROOT="/path/to/project/results_all/${RUN_DIR}"
INPUT_JSONL="${WINDOW_ROOT}/dataset_all.jsonl"
${PYTHON_BIN} ${CODE3}/run_ehrshot_baseline_suite.py --input-jsonl "$INPUT_JSONL" --run-root "$WINDOW_ROOT/outcome_extra_baselines" --seed 42 --top-k 5
