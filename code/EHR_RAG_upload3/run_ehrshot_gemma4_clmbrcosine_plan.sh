#!/bin/bash
#SBATCH --partition=hpg-b200
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=100gb
#SBATCH --time=04:00:00
#SBATCH --output=/path/to/project/logs/%x_%j.out
#SBATCH --error=/path/to/project/logs/%x_%j.err
set -euo pipefail
PYTHON_BIN="${PYTHON_BIN:-/path/to/workspace/aki_data_processing/emnlp_rag_gemma_qwen35/bin/python}"
CODE3="/path/to/project/code/EHR_RAG_upload3"
RUN_DIR="${RUN_DIR:?Must set RUN_DIR}"
PLAN="${PLAN:?Must set PLAN (A/B/C)}"
MAX_SAMPLES="${MAX_SAMPLES:-300}"
WINDOW_ROOT="/path/to/project/results_all/${RUN_DIR}"
INPUT_JSONL="${WINDOW_ROOT}/dataset_all.jsonl"
RUN_ROOT="${WINDOW_ROOT}/outcome_gemma4_ehrshot_clmbrcosine_label_then_reason_plan${PLAN}"
${PYTHON_BIN} ${CODE3}/run_outcome_gemma4_ehrshot_clmbrcosine_plans.py \
    --input-jsonl "$INPUT_JSONL" \
    --run-root "$RUN_ROOT" \
    --top-k 5 \
    --seed 42 \
    --plan "$PLAN" \
    --max-samples "$MAX_SAMPLES"
