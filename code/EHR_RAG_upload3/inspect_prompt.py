#!/usr/bin/env python3
"""Print the actual prompt that's sent to Gemma4 with enable_thinking=True."""
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained(
    "/path/to/workspace/hf_models/Gemma-4-26B-A4B-it",
    trust_remote_code=True,
    local_files_only=True,
)

SYSTEM_PROMPT = (
    "You are an experienced clinical outcome predictor. Return strict JSON only."
)
user = """# Task
Clinical Outcome Prediction: LongLengthOfStay

# Label Definition
0 = not long length of stay
1 = long length of stay

# Current Patient
[patient summary truncated to 1200 chars]

# Similar Patients from Database
Patient 1 (similarity: 0.95):
[neighbour summary truncated to 800 chars]
Outcome: long length of stay (1)

Patient 2 (similarity: 0.93): ...

# Response Format
Return ONLY valid JSON with one key: label. Use 0 for not long length of stay. Use 1 for long length of stay. Example: {"label": 1}"""

messages = [
    {"role": "system", "content": SYSTEM_PROMPT},
    {"role": "user", "content": user},
]
pt = tok.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True,
    enable_thinking=True,
)
print("=== FULL RENDERED PROMPT (enable_thinking=True) ===")
print(pt)
print()
print("=== Total tokens ===")
ids = tok(pt, return_tensors="pt")["input_ids"]
print(ids.shape, "tokens")
