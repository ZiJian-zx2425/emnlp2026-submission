#!/bin/bash
#SBATCH --partition=hpg-b200
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=100gb
#SBATCH --time=08:00:00
#SBATCH --output=/path/to/project/logs/%x_%j.out
#SBATCH --error=/path/to/project/logs/%x_%j.err
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-/path/to/workspace/aki_data_processing/emnlp_rag_gemma_qwen35/bin/python}"
CODE3="/path/to/project/code/EHR_RAG_upload3"
RUN_DIR="${RUN_DIR:?Must set RUN_DIR}"
SUFFIX="${SUFFIX:-}"
KB_INDEX="${KB_INDEX:-/path/to/project/results_all/kb_index_ramehr/kb_index.npz}"
KB_TOP_K="${KB_TOP_K:-5}"
VAL_RANGE="${VAL_RANGE:-0:0}"
TEST_RANGE="${TEST_RANGE:-0:-1}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-1024}"
CHUNK_SIZE="${CHUNK_SIZE:-500}"

WINDOW_ROOT="/path/to/project/results_all/${RUN_DIR}"
INPUT_JSONL="${WINDOW_ROOT}/dataset_all.jsonl"
RUN_ROOT="${WINDOW_ROOT}/outcome_gemma4_ehrshot_clmbrcosine_thinking_proba_short_kb${SUFFIX}"
mkdir -p "${RUN_ROOT}"

${PYTHON_BIN} ${CODE3}/run_outcome_gemma4_ehrshot_clmbrcosine_thinking_proba_short_kb.py \
    --input-jsonl "${INPUT_JSONL}" \
    --run-root "${RUN_ROOT}" \
    --kb-index "${KB_INDEX}" \
    --top-k 5 \
    --kb-top-k "${KB_TOP_K}" \
    --seed 42 \
    --val-range "${VAL_RANGE}" \
    --test-range "${TEST_RANGE}" \
    --max-new-tokens "${MAX_NEW_TOKENS}" \
    --chunk-size "${CHUNK_SIZE}"
