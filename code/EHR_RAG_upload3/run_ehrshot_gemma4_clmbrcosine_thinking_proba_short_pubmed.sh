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
SUFFIX="${SUFFIX:-}"
VAL_RANGE="${VAL_RANGE:-0:0}"
TEST_RANGE="${TEST_RANGE:-0:-1}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-1024}"
CHUNK_SIZE="${CHUNK_SIZE:-100}"
MAX_ROUNDS="${MAX_ROUNDS:-3}"

export NCBI_API_KEY="${NCBI_API_KEY:-}"

WINDOW_ROOT="/path/to/project/results_all/${RUN_DIR}"
INPUT_JSONL="${WINDOW_ROOT}/dataset_all.jsonl"
RUN_ROOT="${WINDOW_ROOT}/outcome_gemma4_ehrshot_clmbrcosine_thinking_proba_short_pubmed${SUFFIX}"
mkdir -p "${RUN_ROOT}"

${PYTHON_BIN} ${CODE3}/run_outcome_gemma4_ehrshot_clmbrcosine_thinking_proba_short_pubmed.py \
    --input-jsonl "${INPUT_JSONL}" \
    --run-root "${RUN_ROOT}" \
    --top-k 5 \
    --seed 42 \
    --val-range "${VAL_RANGE}" \
    --test-range "${TEST_RANGE}" \
    --max-new-tokens "${MAX_NEW_TOKENS}" \
    --chunk-size "${CHUNK_SIZE}" \
    --max-rounds "${MAX_ROUNDS}"
