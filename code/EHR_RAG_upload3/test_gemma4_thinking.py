#!/usr/bin/env python3
"""Quick test of Gemma4 thinking mode: does enable_thinking produce richer reasoning
and better-calibrated label logits?"""
from __future__ import annotations
import argparse, json
from pathlib import Path
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--out-json", type=Path, required=True)
    p.add_argument(
        "--model-path",
        default="/path/to/workspace/hf_models/Gemma-4-26B-A4B-it",
    )
    return p.parse_args()


def main():
    args = parse_args()
    tok = AutoTokenizer.from_pretrained(
        args.model_path, trust_remote_code=True, local_files_only=True
    )
    tok.pad_token_id = tok.pad_token_id or tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        trust_remote_code=True,
        local_files_only=True,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    model.eval()
    tok0 = tok.encode("0", add_special_tokens=False)[0]
    tok1 = tok.encode("1", add_special_tokens=False)[0]

    messages = [
        {
            "role": "system",
            "content": "You are an experienced clinical outcome predictor. Return strict JSON only.",
        },
        {
            "role": "user",
            "content": """# Task
Clinical Outcome Prediction: LongLengthOfStay

# Label Definition
0 = not long length of stay
1 = long length of stay

# Current Patient
Age: 65, Male, WHITE. Diagnoses: acute kidney injury, sepsis, pneumonia, diabetes mellitus type 2. Labs: WBC 15.2, Hemoglobin 9.1, Creatinine 3.8, BUN 45.

# Similar Patients from Database
Patient 1 (similarity: 0.95): Age 62, Male. Diagnoses: AKI, pneumonia. Outcome: long length of stay (1)
Patient 2 (similarity: 0.93): Age 68, Female. Diagnoses: sepsis, diabetes. Outcome: not long length of stay (0)
Patient 3 (similarity: 0.91): Age 70, Male. Diagnoses: AKI, heart failure. Outcome: long length of stay (1)

# Response Format
Return ONLY valid JSON with one key: label. Use 0 for not long length of stay. Use 1 for long length of stay. Example: {"label": 1}""",
        },
    ]

    results = {}

    for think_flag, tag in [(False, "no_thinking"), (True, "with_thinking")]:
        kwargs = {"tokenize": False, "add_generation_prompt": True}
        if think_flag:
            kwargs["enable_thinking"] = True
        pt = tok.apply_chat_template(messages, **kwargs)
        enc = tok(pt, return_tensors="pt", truncation=True, max_length=8192)
        enc = {k: v.to(model.device) for k, v in enc.items()}

        with torch.inference_mode():
            max_new = 1024 if think_flag else 64
            gen_out = model.generate(
                **enc,
                max_new_tokens=max_new,
                do_sample=False,
                return_dict_in_generate=True,
                output_scores=True,
            )
        gen_ids = gen_out.sequences[0][enc["input_ids"].shape[1] :]
        text_keep_special = tok.decode(gen_ids, skip_special_tokens=False)
        text_clean = tok.decode(gen_ids, skip_special_tokens=True)

        # Per-token logit scan for label digit
        scan = []
        for idx in range(len(gen_ids)):
            decoded = tok.decode([gen_ids[idx]]).strip()
            if decoded in ("0", "1"):
                prefix = tok.decode(gen_ids[max(0, idx - 6) : idx]).lower()
                if "label" in prefix or "answer" in prefix:
                    logits_at = gen_out.scores[idx][0]
                    probs = torch.softmax(
                        logits_at[
                            torch.tensor([tok0, tok1], device=logits_at.device)
                        ],
                        dim=0,
                    )
                    scan.append(
                        {
                            "gen_idx": idx,
                            "token": decoded,
                            "p0": float(probs[0].cpu()),
                            "p1": float(probs[1].cpu()),
                        }
                    )

        # Prompt last-token logit (original scoring method)
        with torch.inference_mode():
            outm = model(**enc)
        logits_prompt = outm.logits[0, -1, :]
        probs_prompt = torch.softmax(
            logits_prompt[
                torch.tensor([tok0, tok1], device=logits_prompt.device)
            ],
            dim=0,
        )

        results[tag] = {
            "prompt_rendered_tail": pt[-300:],
            "n_generated_tokens": int(len(gen_ids)),
            "text_with_special": text_keep_special,
            "text_clean": text_clean,
            "prompt_tail_p0": float(probs_prompt[0].cpu()),
            "prompt_tail_p1": float(probs_prompt[1].cpu()),
            "label_token_scans": scan,
        }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(results, indent=2, ensure_ascii=False))
    print(f"Saved to {args.out_json}")


if __name__ == "__main__":
    main()
