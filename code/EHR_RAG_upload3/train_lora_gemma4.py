#!/usr/bin/env python3
"""
LoRA SFT of Gemma-4-E4B-it (dense 7.5B) on one EHRSHOT outcome-prediction
task, using the SAME v2 thinking_proba_short prompt as our zero-shot
evaluation pipeline. Keeps dependencies minimal: transformers + peft only
(no trl), so we control the loss masking ourselves.
"""
from __future__ import annotations
import argparse, json, os, random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset
from transformers import (
    AutoTokenizer, AutoModelForCausalLM,
    TrainingArguments, Trainer, DataCollatorForLanguageModeling,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--train-jsonl", type=Path, required=True)
    p.add_argument("--eval-jsonl", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--model-path", type=str,
                   default="/path/to/workspace/hf_models/google__gemma-4-E4B-it")
    p.add_argument("--max-seq-len", type=int, default=6144)
    # LoRA
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--lora-dropout", type=float, default=0.05)
    p.add_argument("--lora-target-modules", type=str,
                   default="q_proj,k_proj,v_proj,o_proj,up_proj,down_proj")
    # Training
    p.add_argument("--per-device-batch-size", type=int, default=2)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--epochs", type=float, default=1.0)
    p.add_argument("--learning-rate", type=float, default=2e-4)
    p.add_argument("--warmup-ratio", type=float, default=0.03)
    p.add_argument("--logging-steps", type=int, default=10)
    p.add_argument("--save-steps", type=int, default=500)
    p.add_argument("--eval-steps", type=int, default=500)
    p.add_argument("--save-total-limit", type=int, default=10,
                   help="How many intermediate checkpoints to keep. 10 = safe for "
                        "mid-training test; set small to save disk.")
    p.add_argument("--max-steps", type=int, default=-1,
                   help="If >0, overrides epochs (useful for smoke test)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--bf16", action="store_true", default=True)
    p.add_argument("--gradient-checkpointing", action="store_true", default=True)
    p.add_argument("--resume", action="store_true",
                   help="If set, auto-resume from latest checkpoint-N under output-dir.")
    return p.parse_args()


class SFTDataset(Dataset):
    """Builds input_ids and labels (masking prompt, only teach completion)."""
    def __init__(self, jsonl_path, tokenizer, max_len=6144):
        self.rows = [json.loads(l) for l in open(jsonl_path) if l.strip()]
        self.tok = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        r = self.rows[idx]
        messages = [
            {"role": "system", "content": r["system_prompt"]},
            {"role": "user",   "content": r["user_prompt"]},
        ]
        # Prompt portion (up to the model's turn). We compute token ids via
        # chat template with add_generation_prompt=True; that gives us the
        # assistant-side start marker, so any tokens AFTER this are the target.
        prompt_text = self.tok.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
            enable_thinking=False,
        )
        completion_text = r["completion"] + self.tok.eos_token
        full_text = prompt_text + completion_text

        prompt_ids = self.tok(
            prompt_text, add_special_tokens=False, truncation=True,
            max_length=self.max_len,
        )["input_ids"]
        full_ids = self.tok(
            full_text, add_special_tokens=False, truncation=True,
            max_length=self.max_len,
        )["input_ids"]
        labels = list(full_ids)
        # Mask prompt portion so loss is computed only on completion tokens.
        n_prompt = min(len(prompt_ids), len(full_ids))
        labels[:n_prompt] = [-100] * n_prompt
        return {
            "input_ids": full_ids,
            "labels": labels,
            "attention_mask": [1] * len(full_ids),
        }


class PadCollator:
    def __init__(self, tok):
        self.pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    def __call__(self, batch):
        max_len = max(len(b["input_ids"]) for b in batch)
        out_ids, out_lab, out_mask = [], [], []
        for b in batch:
            pad = max_len - len(b["input_ids"])
            out_ids.append(b["input_ids"] + [self.pad_id] * pad)
            out_lab.append(b["labels"] + [-100] * pad)
            out_mask.append(b["attention_mask"] + [0] * pad)
        return {
            "input_ids": torch.tensor(out_ids, dtype=torch.long),
            "labels": torch.tensor(out_lab, dtype=torch.long),
            "attention_mask": torch.tensor(out_mask, dtype=torch.long),
        }


def main():
    args = parse_args()
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    print(f"[lora] loading tokenizer + model from {args.model_path}", flush=True)
    tok = AutoTokenizer.from_pretrained(
        args.model_path, trust_remote_code=True, local_files_only=True
    )
    tok.pad_token_id = tok.pad_token_id or tok.eos_token_id

    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        trust_remote_code=True,
        local_files_only=True,
        torch_dtype=torch.bfloat16 if args.bf16 else torch.float32,
    )

    # ── Gemma-4 specific: unwrap Gemma4ClippableLinear so peft can apply LoRA.
    # Gemma4ClippableLinear(nn.Module) wraps a standard nn.Linear with an
    # output softcap. peft's LoRA only recognizes nn.Linear etc., so we
    # replace each wrapper with its inner Linear. The softcap is a numerical-
    # stability trick on projections and its effect is small; LoRA trains
    # fine without it on fine-tune timescales.
    try:
        from transformers.models.gemma4.modeling_gemma4 import Gemma4ClippableLinear
        n_replaced = 0
        for parent in model.modules():
            for child_name, child in list(parent.named_children()):
                if isinstance(child, Gemma4ClippableLinear):
                    setattr(parent, child_name, child.linear)
                    n_replaced += 1
        print(f"[lora] unwrapped {n_replaced} Gemma4ClippableLinear -> nn.Linear",
              flush=True)
    except ImportError:
        pass

    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()

    target_modules = [m.strip() for m in args.lora_target_modules.split(",") if m.strip()]
    lora_cfg = LoraConfig(
        r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
        bias="none", task_type="CAUSAL_LM", target_modules=target_modules,
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    train_ds = SFTDataset(args.train_jsonl, tok, max_len=args.max_seq_len)
    eval_ds  = SFTDataset(args.eval_jsonl,  tok, max_len=args.max_seq_len)
    print(f"[lora] train={len(train_ds)}  eval={len(eval_ds)}", flush=True)

    targs = TrainingArguments(
        output_dir=str(args.output_dir),
        per_device_train_batch_size=args.per_device_batch_size,
        per_device_eval_batch_size=args.per_device_batch_size,
        gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        learning_rate=args.learning_rate,
        warmup_ratio=args.warmup_ratio,
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        save_total_limit=args.save_total_limit,
        save_strategy="steps",
        eval_strategy="steps",
        eval_steps=args.eval_steps,
        bf16=args.bf16,
        gradient_checkpointing=args.gradient_checkpointing,
        report_to="none",
        dataloader_num_workers=2,
        remove_unused_columns=False,
        seed=args.seed,
    )

    trainer = Trainer(
        model=model, args=targs,
        train_dataset=train_ds, eval_dataset=eval_ds,
        data_collator=PadCollator(tok),
    )
    resume = False
    if args.resume:
        ckpts = sorted(args.output_dir.glob("checkpoint-*"),
                       key=lambda p: int(p.name.split("-")[-1]))
        if ckpts:
            resume = str(ckpts[-1])
            print(f"[lora] resuming from {resume}", flush=True)
        else:
            print(f"[lora] --resume set but no checkpoint-* found under {args.output_dir}; starting fresh.", flush=True)
    trainer.train(resume_from_checkpoint=resume if resume else None)
    trainer.save_model(str(args.output_dir))
    tok.save_pretrained(str(args.output_dir))
    print(f"[lora] DONE. saved adapter to {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
