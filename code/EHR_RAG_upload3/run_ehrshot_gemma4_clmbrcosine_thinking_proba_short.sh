#!/bin/bash
#SBATCH --partition=hpg-b200
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:2
#SBATCH --mem=200gb
#SBATCH --time=08:00:00
#SBATCH --output=/path/to/project/logs/%x_%j.out
#SBATCH --error=/path/to/project/logs/%x_%j.err
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-/path/to/workspace/aki_data_processing/emnlp_rag_gemma_qwen35/bin/python}"
CODE3="/path/to/project/code/EHR_RAG_upload3"
RUN_DIR="${RUN_DIR:?Must set RUN_DIR}"
SUFFIX="${SUFFIX:-}"
MAX_SAMPLES="${MAX_SAMPLES:-1000}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-1024}"
CHUNK_SIZE="${CHUNK_SIZE:-200}"
NPROC="${NPROC:-2}"
SKIP_VAL="${SKIP_VAL:-1}"   # default 1 = skip val inference; metric uses thr=0.5

WINDOW_ROOT="/path/to/project/results_all/${RUN_DIR}"
INPUT_JSONL="${WINDOW_ROOT}/dataset_all.jsonl"
RUN_ROOT="${WINDOW_ROOT}/outcome_gemma4_ehrshot_clmbrcosine_thinking_proba_short${SUFFIX}"
mkdir -p "${RUN_ROOT}"

MASTER_PORT=$(( (RANDOM % 20000) + 20000 ))

SKIP_VAL_FLAG=""
if [[ "${SKIP_VAL}" == "1" ]]; then
  SKIP_VAL_FLAG="--skip-val"
fi

${PYTHON_BIN} -m torch.distributed.run \
    --nproc_per_node="${NPROC}" \
    --master_port="${MASTER_PORT}" \
    ${CODE3}/run_outcome_gemma4_ehrshot_clmbrcosine_thinking_proba_short.py \
    --input-jsonl "${INPUT_JSONL}" \
    --run-root "${RUN_ROOT}" \
    --top-k 5 \
    --seed 42 \
    --max-samples "${MAX_SAMPLES}" \
    --max-new-tokens "${MAX_NEW_TOKENS}" \
    --chunk-size "${CHUNK_SIZE}" \
    ${SKIP_VAL_FLAG}
