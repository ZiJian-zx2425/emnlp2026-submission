#!/bin/bash
#SBATCH --job-name=lora_eval
#SBATCH --output=/path/to/project/logs/%x_%j.out
#SBATCH --error=/path/to/project/logs/%x_%j.err
#SBATCH --partition=hpg-b200
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=80gb
#SBATCH --time=12:00:00
#SBATCH --account=ACCOUNT_NAME
#SBATCH --qos=QOS_NAME
set -euo pipefail

# Run a specific LoRA checkpoint on val + test of one task.
# Required env:
#   TASK       (LongLengthOfStay | Readmission30d | ICUTransfer)
#   CKPT       absolute path to adapter checkpoint dir
#              (e.g. .../lora_sft_gemma4_e4b_undersample/ckpt/checkpoint-300)
# Optional:
#   VAL_RANGE  (default "0:-1" = full val)
#   TEST_RANGE (default "0:-1" = full test)
#   OUT_SUFFIX tag appended to output dir (e.g. "_ckpt300")

PYTHON_BIN="${PYTHON_BIN:-/path/to/workspace/aki_data_processing/emnlp_rag_gemma_qwen35/bin/python}"
CODE3="/path/to/project/code/EHR_RAG_upload3"

TASK="${TASK:?Must set TASK}"
CKPT="${CKPT:?Must set CKPT (adapter checkpoint dir)}"
VAL_RANGE="${VAL_RANGE:-0:-1}"
TEST_RANGE="${TEST_RANGE:-0:-1}"
OUT_SUFFIX="${OUT_SUFFIX:-_$(basename "${CKPT}")}"

DATASET_DIR="${DATASET_DIR:-s1_ehrshot_patientlevel/batch_0_19}"
WINDOW_ROOT="/path/to/project/results_all/${DATASET_DIR}/${TASK}"
INPUT_JSONL="${WINDOW_ROOT}/dataset_all.jsonl"
OUT_ROOT="${WINDOW_ROOT}/outcome_lora_gemma4_e4b${OUT_SUFFIX}"
mkdir -p "${OUT_ROOT}"

echo "TASK=${TASK}"
echo "CKPT=${CKPT}"
echo "OUT_ROOT=${OUT_ROOT}"
echo "VAL=${VAL_RANGE}  TEST=${TEST_RANGE}"
echo "host=$(hostname)  date=$(date)"

${PYTHON_BIN} "${CODE3}/eval_lora_checkpoint.py" \
    --input-jsonl "${INPUT_JSONL}" \
    --checkpoint "${CKPT}" \
    --out-root "${OUT_ROOT}" \
    --val-range "${VAL_RANGE}" \
    --test-range "${TEST_RANGE}" \
    --top-k 5 \
    --max-seq-len 6144 \
    --max-new-tokens 32

echo "✅ eval done: $(date)"
