#!/bin/bash
#SBATCH --job-name=lora_train
#SBATCH --output=/path/to/project/logs/%x_%j.out
#SBATCH --error=/path/to/project/logs/%x_%j.err
#SBATCH --partition=hpg-b200
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=100gb
#SBATCH --time=12:00:00
#SBATCH --account=ACCOUNT_NAME
#SBATCH --qos=QOS_NAME
set -euo pipefail

# Full-scale LoRA training on one task.
# Required env: TASK  (LongLengthOfStay | Readmission30d | ICUTransfer)
# Optional: EPOCHS, BALANCE, LR, LORA_R

PYTHON_BIN="${PYTHON_BIN:-/path/to/workspace/aki_data_processing/emnlp_rag_gemma_qwen35/bin/python}"
CODE3="/path/to/project/code/EHR_RAG_upload3"
MODEL_PATH="${MODEL_PATH:-/path/to/workspace/hf_models/google__gemma-4-E4B-it}"

TASK="${TASK:?Must set TASK}"
EPOCHS="${EPOCHS:-2}"
BALANCE="${BALANCE:-undersample}"
LR="${LR:-2e-4}"
LORA_R="${LORA_R:-16}"
MAX_SEQ="${MAX_SEQ:-6144}"
PER_DEV_BS="${PER_DEV_BS:-2}"
GRAD_ACCUM="${GRAD_ACCUM:-8}"

DATASET_DIR="${DATASET_DIR:-s1_ehrshot_patientlevel/batch_0_19}"
WINDOW_ROOT="/path/to/project/results_all/${DATASET_DIR}/${TASK}"
INPUT_JSONL="${WINDOW_ROOT}/dataset_all.jsonl"

OUT_ROOT="${WINDOW_ROOT}/lora_sft_gemma4_e4b_${BALANCE}"
DATA_DIR="${OUT_ROOT}/data"
CKPT_DIR="${OUT_ROOT}/ckpt"
mkdir -p "${DATA_DIR}" "${CKPT_DIR}"

echo "===================================================================="
echo "TASK=${TASK}  BALANCE=${BALANCE}  EPOCHS=${EPOCHS}  LR=${LR}"
echo "MODEL=${MODEL_PATH}"
echo "OUT_ROOT=${OUT_ROOT}"
echo "host=$(hostname)  date=$(date)"
echo "===================================================================="

# Step 1: prepare (skip if already there)
if [[ -s "${DATA_DIR}/train.jsonl" ]]; then
  echo "[prepare] reusing ${DATA_DIR}/train.jsonl ($(wc -l < "${DATA_DIR}/train.jsonl") lines)"
else
  ${PYTHON_BIN} "${CODE3}/prepare_lora_sft_data.py" \
      --input-jsonl "${INPUT_JSONL}" \
      --out-train "${DATA_DIR}/train.jsonl" \
      --out-val   "${DATA_DIR}/val.jsonl" \
      --max-train 0 \
      --max-val 200 \
      --balance "${BALANCE}" \
      --seed 42
fi

# Step 2: LoRA training (auto-resumes if ckpt-* exists under CKPT_DIR)
RESUME_FLAG=""
if compgen -G "${CKPT_DIR}/checkpoint-*" > /dev/null; then
  echo "[lora] detected existing checkpoints under ${CKPT_DIR}; will pass --resume"
  RESUME_FLAG="--resume"
fi

${PYTHON_BIN} "${CODE3}/train_lora_gemma4.py" \
    --train-jsonl "${DATA_DIR}/train.jsonl" \
    --eval-jsonl  "${DATA_DIR}/val.jsonl" \
    --output-dir  "${CKPT_DIR}" \
    --model-path  "${MODEL_PATH}" \
    --max-seq-len "${MAX_SEQ}" \
    --per-device-batch-size "${PER_DEV_BS}" \
    --grad-accum "${GRAD_ACCUM}" \
    --epochs "${EPOCHS}" \
    --learning-rate "${LR}" \
    --lora-r "${LORA_R}" \
    --warmup-ratio 0.03 \
    --logging-steps 20 \
    --save-steps 50 \
    --save-total-limit 20 \
    --eval-steps 50 \
    --seed 42 \
    ${RESUME_FLAG}

echo ""
echo "✅ LoRA train complete: $(date)"
