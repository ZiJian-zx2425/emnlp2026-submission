#!/usr/bin/env bash
#SBATCH --job-name=readm500_g4tokL
#SBATCH --output=/path/to/project/logs/%x_%A_%a.out
#SBATCH --error=/path/to/project/logs/%x_%A_%a.err
#SBATCH --partition=hpg-b200
#SBATCH --array=0-19
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=16gb
#SBATCH --time=06:00:00
#SBATCH --account=ACCOUNT_NAME
#SBATCH --qos=QOS_NAME
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-/path/to/workspace/aki_data_processing/emnlp_rag_gemma_qwen35/bin/python}"
ROOT="/path/to/project"
CODE3="${ROOT}/code/EHR_RAG_upload3"
MODEL_PATH="${MODEL_PATH:-/path/to/workspace/hf_models/Gemma-4-26B-A4B-it}"
DEVICE_MAP="${DEVICE_MAP:-single}"
OUT_SUFFIX="${OUT_SUFFIX:-}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-768}"
MAX_INPUT_TOKENS="${MAX_INPUT_TOKENS:-8192}"
OUT_DIR="${OUT_DIR:-${ROOT}/paper/research/analyses/readmission_trace_prompt_residual_500_localg4_binarytoken${OUT_SUFFIX}}"
TASK_ID="${SLURM_ARRAY_TASK_ID}"
ARM_A="${ARM_A:-A_top10}"
ARM_B="${ARM_B:-B_top30}"
if [ "${TASK_ID}" -lt 10 ]; then
  ARM="${ARM_A}"
  SHARD="${TASK_ID}"
else
  ARM="${ARM_B}"
  SHARD="$((TASK_ID - 10))"
fi

cd "${ROOT}"
mkdir -p "${OUT_DIR}" "/path/to/project/logs"

"${PYTHON_BIN}" "${CODE3}/build_readmission_trace_prompt_residual_judge.py"   --arm "${ARM}"   --out-dir "${OUT_DIR}"   --num-shards 10   --shard-index "${SHARD}" \
  --backend local_gemma4 \
  --model-path "${MODEL_PATH}" \
  --device-map "${DEVICE_MAP}" \
  --max-new-tokens "${MAX_NEW_TOKENS}" \
  --max-input-tokens "${MAX_INPUT_TOKENS}" \
  --mode binary_token_logits
