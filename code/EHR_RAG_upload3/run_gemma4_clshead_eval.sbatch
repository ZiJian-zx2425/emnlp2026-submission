#!/bin/bash
#SBATCH --job-name=clshead_eval
#SBATCH --output=/path/to/project/logs/%x_%j.out
#SBATCH --error=/path/to/project/logs/%x_%j.err
#SBATCH --partition=hpg-b200
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=80gb
#SBATCH --time=06:00:00
#SBATCH --account=ACCOUNT_NAME
#SBATCH --qos=QOS_NAME
set -euo pipefail

# Eval Gemma-4 + classification head checkpoint on val + test of one task.
#   TASK            (LongLengthOfStay | Readmission30d | ICUTransfer)
#   DATASET_DIR     default = s1_ehrshot_patientlevel/batch_0_19
#   FREEZE          1 → frozen probe (no LoRA), 0 → LoRA + head
#   CKPT            checkpoint dir (must contain cls_head.pt; LoRA adapter if FREEZE=0)
#   VAL_RANGE / TEST_RANGE  default 0:-1 (full)
#   OUT_SUFFIX      tag appended to output dir

PYTHON_BIN="${PYTHON_BIN:-/path/to/workspace/aki_data_processing/emnlp_rag_gemma_qwen35/bin/python}"
CODE3="/path/to/project/code/EHR_RAG_upload3"

TASK="${TASK:?Must set TASK}"
CKPT="${CKPT:?Must set CKPT}"
FREEZE="${FREEZE:-0}"
VAL_RANGE="${VAL_RANGE:-0:-1}"
TEST_RANGE="${TEST_RANGE:-0:-1}"
OUT_SUFFIX="${OUT_SUFFIX:-_$(basename "${CKPT}")}"

DATASET_DIR="${DATASET_DIR:-s1_ehrshot_patientlevel/batch_0_19}"
WINDOW_ROOT="/path/to/project/results_all/${DATASET_DIR}/${TASK}"
INPUT_JSONL="${WINDOW_ROOT}/dataset_all.jsonl"

if [[ "${FREEZE}" == "1" ]]; then
  ARM_TAG="frozen_probe"
  NO_LORA_FLAG="--no-lora"
else
  ARM_TAG="lora_clshead"
  NO_LORA_FLAG=""
fi

OUT_ROOT="${WINDOW_ROOT}/outcome_gemma4_${ARM_TAG}${OUT_SUFFIX}"
mkdir -p "${OUT_ROOT}"

echo "TASK=${TASK}  FREEZE=${FREEZE}  ARM=${ARM_TAG}"
echo "CKPT=${CKPT}"
echo "OUT_ROOT=${OUT_ROOT}"
echo "VAL=${VAL_RANGE}  TEST=${TEST_RANGE}"
echo "host=$(hostname)  date=$(date)"

${PYTHON_BIN} "${CODE3}/eval_gemma4_clshead.py" \
    --input-jsonl "${INPUT_JSONL}" \
    --checkpoint "${CKPT}" \
    --out-root "${OUT_ROOT}" \
    --val-range "${VAL_RANGE}" \
    --test-range "${TEST_RANGE}" \
    --top-k 5 \
    --max-seq-len 6144 \
    ${NO_LORA_FLAG}

echo "✅ clshead eval done: $(date)"
