#!/bin/bash
#SBATCH --job-name=lora_smoke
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

# Smoke test: one task, 50 train samples, 20 val, 10 steps, verify pipeline.
# If this passes, the full-scale sbatch uses the same code with max_train=0
# and epochs=2.

PYTHON_BIN="${PYTHON_BIN:-/path/to/workspace/aki_data_processing/emnlp_rag_gemma_qwen35/bin/python}"
CODE3="/path/to/project/code/EHR_RAG_upload3"

TASK="${TASK:-LongLengthOfStay}"
MODEL_PATH="${MODEL_PATH:-/path/to/workspace/hf_models/google__gemma-4-E4B-it}"

WINDOW_ROOT="/path/to/project/results_all/s1_ehrshot_patientlevel/batch_0_19/${TASK}"
INPUT_JSONL="${WINDOW_ROOT}/dataset_all.jsonl"

SMOKE_ROOT="${WINDOW_ROOT}/lora_sft_smoke"
DATA_DIR="${SMOKE_ROOT}/data"
CKPT_DIR="${SMOKE_ROOT}/ckpt"
mkdir -p "${DATA_DIR}" "${CKPT_DIR}"

echo "[smoke] TASK=${TASK}"
echo "[smoke] MODEL_PATH=${MODEL_PATH}"
echo "[smoke] DATA_DIR=${DATA_DIR}"
echo "[smoke] CKPT_DIR=${CKPT_DIR}"
echo "[smoke] host=$(hostname)  date=$(date)"

# Step 1: tiny data prep (50 train + 20 val, balanced)
${PYTHON_BIN} "${CODE3}/prepare_lora_sft_data.py" \
    --input-jsonl "${INPUT_JSONL}" \
    --out-train "${DATA_DIR}/train.jsonl" \
    --out-val   "${DATA_DIR}/val.jsonl" \
    --max-train 50 \
    --max-val 20 \
    --balance undersample \
    --seed 42

# Step 2: 10-step LoRA training
${PYTHON_BIN} "${CODE3}/train_lora_gemma4.py" \
    --train-jsonl "${DATA_DIR}/train.jsonl" \
    --eval-jsonl  "${DATA_DIR}/val.jsonl" \
    --output-dir  "${CKPT_DIR}" \
    --model-path  "${MODEL_PATH}" \
    --max-seq-len 4096 \
    --per-device-batch-size 1 \
    --grad-accum 2 \
    --max-steps 10 \
    --save-steps 5 \
    --eval-steps 5 \
    --logging-steps 1

# Step 3: verify the adapter can be reloaded + generate once
CKPT_DIR="${CKPT_DIR}" ${PYTHON_BIN} - <<'PYEOF'
import torch, json, os
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

MODEL = "/path/to/workspace/hf_models/google__gemma-4-E4B-it"
CKPT = os.environ["CKPT_DIR"]
print(f"[verify] reloading adapter from {CKPT}")
tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True, local_files_only=True)
model = AutoModelForCausalLM.from_pretrained(MODEL, trust_remote_code=True, local_files_only=True, torch_dtype=torch.bfloat16).to("cuda:0")

# Same unwrap as training: peft still only knows nn.Linear.
try:
    from transformers.models.gemma4.modeling_gemma4 import Gemma4ClippableLinear
    n = 0
    for parent in model.modules():
        for cn, child in list(parent.named_children()):
            if isinstance(child, Gemma4ClippableLinear):
                setattr(parent, cn, child.linear); n += 1
    print(f"[verify] unwrapped {n} Gemma4ClippableLinear")
except ImportError:
    pass

model = PeftModel.from_pretrained(model, CKPT, is_trainable=False)
model.eval()
prompt = "# Task\nClinical Outcome Prediction: LongLengthOfStay\n\n# Label Definition\n0 = not long length of stay\n1 = long length of stay\n\n# Current Patient\n(toy)\n\n# Similar Patients from Database\n(toy)\n\n# Reasoning Constraints\n- Reason concisely.\n\n# Response Format\nOutput ONLY valid JSON. Example: {\"probability\": 0.5}"
messages = [{"role": "system", "content": "You are an experienced clinical outcome predictor. Return strict JSON only."},
            {"role": "user", "content": prompt}]
pt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
enc = tok(pt, return_tensors="pt", truncation=True, max_length=4096).to("cuda:0")
with torch.inference_mode():
    out = model.generate(**enc, max_new_tokens=32, do_sample=False)
text = tok.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True)
print("[verify] generated text:", repr(text))
print("[verify] OK — adapter loads and produces output.")
PYEOF

echo ""
echo "✅ smoke test complete: $(date)"
