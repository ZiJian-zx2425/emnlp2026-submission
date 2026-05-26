#!/bin/bash
#SBATCH --job-name=clshead_smoke
#SBATCH --output=/path/to/project/logs/%x_%j.out
#SBATCH --error=/path/to/project/logs/%x_%j.err
#SBATCH --partition=hpg-b200
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=100gb
#SBATCH --time=00:30:00
#SBATCH --account=ACCOUNT_NAME
#SBATCH --qos=QOS_NAME
set -euo pipefail

# Smoke test: train 10 steps in BOTH modes (frozen + lora), verify cls_head saves
# + reload pipeline, then run eval on tiny slice.

PYTHON_BIN="${PYTHON_BIN:-/path/to/workspace/aki_data_processing/emnlp_rag_gemma_qwen35/bin/python}"
CODE3="/path/to/project/code/EHR_RAG_upload3"
TASK="${TASK:-LongLengthOfStay}"
DATASET_DIR="s1_ehrshot/batch_0_19"
WINDOW_ROOT="/path/to/project/results_all/${DATASET_DIR}/${TASK}"
DATA_DIR="${WINDOW_ROOT}/lora_sft_gemma4_e4b_undersample/data"

echo "[smoke] using prepared data at ${DATA_DIR}"
ls "${DATA_DIR}"

# ── Test 1: LoRA + cls head, 10 steps
SMOKE_OUT_LORA="/tmp/clshead_smoke_lora_${SLURM_JOB_ID:-local}"
echo "===== [TEST 1] LoRA + cls head (10 steps) ====="
${PYTHON_BIN} "${CODE3}/train_gemma4_clshead.py" \
    --train-jsonl "${DATA_DIR}/train.jsonl" \
    --eval-jsonl  "${DATA_DIR}/val.jsonl" \
    --output-dir  "${SMOKE_OUT_LORA}" \
    --max-seq-len 4096 \
    --per-device-batch-size 1 --grad-accum 2 \
    --max-steps 10 --logging-steps 2 \
    --save-steps 5 --eval-steps 5 \
    --learning-rate 2e-4 --lora-r 16 --epochs 1
ls -la "${SMOKE_OUT_LORA}"
ls -la "${SMOKE_OUT_LORA}/checkpoint-10/"

# Verify cls_head.pt exists at the checkpoint
if [[ ! -s "${SMOKE_OUT_LORA}/checkpoint-10/cls_head.pt" ]]; then
  echo "[smoke] ERROR: cls_head.pt not saved!"; exit 1
fi
echo "[smoke] ✅ TEST 1 train OK + cls_head.pt saved"

# ── Test 2: Frozen probe, 10 steps
SMOKE_OUT_FROZ="/tmp/clshead_smoke_frozen_${SLURM_JOB_ID:-local}"
echo "===== [TEST 2] Frozen probe (10 steps) ====="
${PYTHON_BIN} "${CODE3}/train_gemma4_clshead.py" \
    --train-jsonl "${DATA_DIR}/train.jsonl" \
    --eval-jsonl  "${DATA_DIR}/val.jsonl" \
    --output-dir  "${SMOKE_OUT_FROZ}" \
    --freeze-backbone \
    --max-seq-len 4096 \
    --per-device-batch-size 1 --grad-accum 2 \
    --max-steps 10 --logging-steps 2 \
    --save-steps 5 --eval-steps 5 \
    --learning-rate 1e-3 --epochs 1
ls -la "${SMOKE_OUT_FROZ}"
ls -la "${SMOKE_OUT_FROZ}/checkpoint-10/"

if [[ ! -s "${SMOKE_OUT_FROZ}/checkpoint-10/cls_head.pt" ]]; then
  echo "[smoke] ERROR: cls_head.pt not saved (frozen)!"; exit 1
fi
echo "[smoke] ✅ TEST 2 train OK + cls_head.pt saved"

# ── Test 3: Eval LoRA ckpt on a 5-row slice
echo "===== [TEST 3] Eval LoRA ckpt (5 val + 5 test rows) ====="
${PYTHON_BIN} "${CODE3}/eval_gemma4_clshead.py" \
    --input-jsonl "${WINDOW_ROOT}/dataset_all.jsonl" \
    --checkpoint "${SMOKE_OUT_LORA}/checkpoint-10" \
    --out-root "/tmp/clshead_eval_smoke_lora_${SLURM_JOB_ID:-local}" \
    --val-range "0:5" --test-range "0:5" \
    --max-seq-len 4096
echo "[smoke] ✅ TEST 3 LoRA eval OK"

# ── Test 4: Eval frozen ckpt on a 5-row slice
echo "===== [TEST 4] Eval frozen ckpt (5 val + 5 test rows) ====="
${PYTHON_BIN} "${CODE3}/eval_gemma4_clshead.py" \
    --input-jsonl "${WINDOW_ROOT}/dataset_all.jsonl" \
    --checkpoint "${SMOKE_OUT_FROZ}/checkpoint-10" \
    --out-root "/tmp/clshead_eval_smoke_frozen_${SLURM_JOB_ID:-local}" \
    --no-lora \
    --val-range "0:5" --test-range "0:5" \
    --max-seq-len 4096
echo "[smoke] ✅ TEST 4 Frozen eval OK"

# Cleanup tmp
rm -rf "${SMOKE_OUT_LORA}" "${SMOKE_OUT_FROZ}" \
       "/tmp/clshead_eval_smoke_lora_${SLURM_JOB_ID:-local}" \
       "/tmp/clshead_eval_smoke_frozen_${SLURM_JOB_ID:-local}"

echo ""
echo "✅ ALL SMOKE TESTS PASSED: $(date)"
