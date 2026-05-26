#!/usr/bin/env python3
"""
Train Gemma-4-E4B as a binary-outcome classifier:

    base Gemma-4 (LoRA-wrapped, optionally frozen)
        → take last-non-pad token's last-layer hidden state
        → Linear(hidden, 1) → sigmoid → BCE loss

This bypasses the JSON-format cross-entropy collapse seen in the SFT-style
LoRA run (`train_lora_gemma4.py`) by giving the gradient a single scalar
logit per example.

Modes:
    --freeze-backbone   (Option A: linear probe — only the cls head trains)
    no flag             (Option B: LoRA on q/k/v/o/up/gate/down + cls head)

Reuses the JSONL produced by `prepare_lora_sft_data.py` — that file already
carries `system_prompt`, `user_prompt`, and `gold` (int 0/1).
"""
from __future__ import annotations
import argparse
import json
import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    Trainer,
    TrainingArguments,
    TrainerCallback,
    EarlyStoppingCallback,
)
from peft import LoraConfig, get_peft_model, PeftModel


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
                   default="q_proj,k_proj,v_proj,o_proj,up_proj,gate_proj,down_proj")
    p.add_argument("--freeze-backbone", action="store_true",
                   help="Linear probe — keep base model frozen, only train cls head.")
    # Training
    p.add_argument("--per-device-batch-size", type=int, default=2)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--epochs", type=float, default=2.0)
    p.add_argument("--learning-rate", type=float, default=2e-4)
    p.add_argument("--head-learning-rate", type=float, default=None,
                   help="Optional separate LR for cls head (default = learning-rate)")
    p.add_argument("--warmup-ratio", type=float, default=0.03)
    p.add_argument("--logging-steps", type=int, default=20)
    p.add_argument("--save-steps", type=int, default=100)
    p.add_argument("--eval-steps", type=int, default=100)
    p.add_argument("--save-total-limit", type=int, default=20)
    p.add_argument("--max-steps", type=int, default=-1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--bf16", action="store_true", default=True)
    p.add_argument("--gradient-checkpointing", action="store_true", default=True)
    p.add_argument("--resume", action="store_true",
                   help="If set, auto-resume from latest checkpoint-N under output-dir.")
    p.add_argument("--early-stop-patience", type=int, default=3,
                   help="Stop training if eval_loss doesn't improve for this many eval rounds.")
    p.add_argument("--early-stop-threshold", type=float, default=1e-3,
                   help="Min absolute improvement in eval_loss to count as progress.")
    return p.parse_args()


# ─────────────────────── data ───────────────────────
class ClsDataset(Dataset):
    """Reads {system_prompt, user_prompt, gold} JSONL → tokenized prompt + binary label."""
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
        prompt_text = self.tok.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
            enable_thinking=False,
        )
        ids = self.tok(prompt_text, add_special_tokens=False, truncation=True,
                       max_length=self.max_len)["input_ids"]
        return {
            "input_ids": ids,
            "attention_mask": [1] * len(ids),
            "labels": int(r["gold"]),
        }


class PadCollator:
    def __init__(self, tok):
        self.pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    def __call__(self, batch):
        max_len = max(len(b["input_ids"]) for b in batch)
        ids, att, lab = [], [], []
        for b in batch:
            pad = max_len - len(b["input_ids"])
            ids.append(b["input_ids"] + [self.pad_id] * pad)
            att.append(b["attention_mask"] + [0] * pad)
            lab.append(b["labels"])
        return {
            "input_ids": torch.tensor(ids, dtype=torch.long),
            "attention_mask": torch.tensor(att, dtype=torch.long),
            "labels": torch.tensor(lab, dtype=torch.float),
        }


# ─────────────────────── model ───────────────────────
class GemmaForBinaryClassification(nn.Module):
    """Wrap a (frozen or LoRA) Gemma CausalLM into a binary classifier:
        last_non_pad_token's last hidden state → Linear(H, 1) → BCE-with-logits."""
    def __init__(self, base_model: nn.Module, hidden_size: int):
        super().__init__()
        self.base_model = base_model
        self.cls_head = nn.Linear(hidden_size, 1)
        # Init small to avoid early saturation
        nn.init.normal_(self.cls_head.weight, std=0.02)
        nn.init.zeros_(self.cls_head.bias)

    def forward(self, input_ids, attention_mask, labels=None):
        out = self.base_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
            use_cache=False,
            return_dict=True,
        )
        hidden = out.hidden_states[-1]                      # [B, T, H]
        last_idx = attention_mask.long().sum(dim=1).clamp_min(1) - 1   # [B]
        pooled = hidden[torch.arange(hidden.size(0), device=hidden.device), last_idx]  # [B, H]
        logits = self.cls_head(pooled.to(self.cls_head.weight.dtype)).squeeze(-1)      # [B]
        loss = None
        if labels is not None:
            loss = F.binary_cross_entropy_with_logits(logits, labels.float())
        return {"logits": logits, "loss": loss}

    # Delegate model-level utilities so HF Trainer doesn't trip on the wrapper.
    # (Without these, Trainer.train() crashes with
    #  AttributeError: 'GemmaForBinaryClassification' object has no attribute
    #  'gradient_checkpointing_enable'.)
    def gradient_checkpointing_enable(self, *args, **kwargs):
        if hasattr(self.base_model, "gradient_checkpointing_enable"):
            self.base_model.gradient_checkpointing_enable(*args, **kwargs)

    def gradient_checkpointing_disable(self, *args, **kwargs):
        if hasattr(self.base_model, "gradient_checkpointing_disable"):
            self.base_model.gradient_checkpointing_disable(*args, **kwargs)

    def enable_input_require_grads(self, *args, **kwargs):
        if hasattr(self.base_model, "enable_input_require_grads"):
            self.base_model.enable_input_require_grads(*args, **kwargs)


def unwrap_clippable(model):
    try:
        from transformers.models.gemma4.modeling_gemma4 import Gemma4ClippableLinear
    except ImportError:
        return 0
    n = 0
    for parent in model.modules():
        for cn, child in list(parent.named_children()):
            if isinstance(child, Gemma4ClippableLinear):
                setattr(parent, cn, child.linear)
                n += 1
    return n


# ─────────────────────── custom Trainer ───────────────────────
class ClsHeadTrainer(Trainer):
    """Only persist {LoRA adapter + cls_head + tokenizer} per checkpoint
    — NOT the full Gemma-4 base state (which would be ~15GB per ckpt).
    Without this override HF saves model.state_dict() of our nn.Module
    wrapper, defeating the LoRA adapter-only file convention."""

    def _save(self, output_dir=None, state_dict=None):
        out = Path(output_dir) if output_dir else Path(self.args.output_dir)
        out.mkdir(parents=True, exist_ok=True)
        bb = self.model.base_model
        # PeftModel exposes save_pretrained that writes adapter only
        if isinstance(bb, PeftModel):
            bb.save_pretrained(str(out))
        # Frozen-backbone case: no adapter to write; cls_head suffices.
        torch.save(self.model.cls_head.state_dict(), out / "cls_head.pt")
        # HF Trainer renamed `tokenizer` → `processing_class` somewhere around
        # transformers 4.46. Try both for forward/backward compatibility.
        proc = getattr(self, "processing_class", None) or getattr(self, "tokenizer", None)
        if proc is not None:
            try:
                proc.save_pretrained(str(out))
            except Exception:
                pass
        torch.save(self.args, out / "training_args.bin")


# ─────────────────────── main ───────────────────────
def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    print(f"[clshead] mode = {'FROZEN linear probe' if args.freeze_backbone else 'LoRA + cls head'}", flush=True)
    print(f"[clshead] loading tokenizer + base model from {args.model_path}", flush=True)
    tok = AutoTokenizer.from_pretrained(
        args.model_path, trust_remote_code=True, local_files_only=True,
    )
    tok.pad_token_id = tok.pad_token_id or tok.eos_token_id

    base = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        trust_remote_code=True,
        local_files_only=True,
        torch_dtype=torch.bfloat16 if args.bf16 else torch.float32,
    )
    n = unwrap_clippable(base)
    print(f"[clshead] unwrapped {n} Gemma4ClippableLinear", flush=True)
    # Gemma-4 is multimodal; hidden_size lives under .text_config (fall back for safety)
    if hasattr(base.config, "hidden_size"):
        hidden_size = base.config.hidden_size
    elif hasattr(base.config, "text_config") and hasattr(base.config.text_config, "hidden_size"):
        hidden_size = base.config.text_config.hidden_size
    else:
        # Last resort: probe via embedding shape
        emb_w = base.get_input_embeddings().weight
        hidden_size = emb_w.shape[-1]
    print(f"[clshead] hidden_size = {hidden_size}", flush=True)

    # Apply LoRA (B mode) OR freeze (A mode)
    if args.freeze_backbone:
        for p in base.parameters():
            p.requires_grad = False
        # but we still want to compute hidden states; gradient_checkpointing has no effect when frozen
        backbone = base
    else:
        if args.gradient_checkpointing:
            base.gradient_checkpointing_enable()
            base.enable_input_require_grads()
        target_modules = [m.strip() for m in args.lora_target_modules.split(",") if m.strip()]
        lora_cfg = LoraConfig(
            r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
            bias="none", task_type="CAUSAL_LM", target_modules=target_modules,
        )
        backbone = get_peft_model(base, lora_cfg)
        backbone.print_trainable_parameters()

    classifier = GemmaForBinaryClassification(backbone, hidden_size)

    # Optionally load existing cls_head if resuming
    if args.resume:
        ckpts = sorted(args.output_dir.glob("checkpoint-*"),
                       key=lambda p: int(p.name.split("-")[-1]))
        if ckpts:
            head_path = ckpts[-1] / "cls_head.pt"
            if head_path.exists():
                sd = torch.load(head_path, map_location="cpu")
                classifier.cls_head.load_state_dict(sd)
                print(f"[clshead] loaded cls_head from {head_path}", flush=True)

    # Datasets
    train_ds = ClsDataset(args.train_jsonl, tok, max_len=args.max_seq_len)
    eval_ds = ClsDataset(args.eval_jsonl, tok, max_len=args.max_seq_len)
    print(f"[clshead] train={len(train_ds)}  eval={len(eval_ds)}", flush=True)

    # TrainingArguments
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
        # We already manually called base.gradient_checkpointing_enable() before
        # wrapping with GemmaForBinaryClassification; setting this to True would
        # make HF Trainer try to call .gradient_checkpointing_enable() on the
        # wrapper too. The delegation methods above forward such calls to the
        # base model anyway, but keeping this False avoids double-enable.
        gradient_checkpointing=False,
        report_to="none",
        dataloader_num_workers=2,
        remove_unused_columns=False,
        seed=args.seed,
        # Early stop based on eval_loss — needs the metric registered + sane direction
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        # Don't try to load_best_model_at_end — our custom save format isn't a full
        # HF state_dict, so let the post-hoc eval pick the best ckpt by reading
        # log_history. Best ckpt is whichever EarlyStopping saw lowest eval_loss at.
        load_best_model_at_end=False,
    )

    trainer = ClsHeadTrainer(
        model=classifier,
        args=targs,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        data_collator=PadCollator(tok),
        callbacks=[EarlyStoppingCallback(
            early_stopping_patience=args.early_stop_patience,
            early_stopping_threshold=args.early_stop_threshold,
        )],
    )

    # Decide where to resume from
    resume_arg = None
    if args.resume:
        ckpts = sorted(args.output_dir.glob("checkpoint-*"),
                       key=lambda p: int(p.name.split("-")[-1]))
        if ckpts:
            resume_arg = str(ckpts[-1])
            print(f"[clshead] resuming HF Trainer state from {resume_arg}", flush=True)

    trainer.train(resume_from_checkpoint=resume_arg)

    # Final save (uses our overridden _save: adapter + cls_head + tokenizer)
    trainer.save_model(str(args.output_dir))
    print(f"[clshead] DONE. saved adapter (if LoRA) + cls_head to {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
