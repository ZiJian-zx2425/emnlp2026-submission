#!/usr/bin/env python3
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import re
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any


ROOT = Path("/path/to/project")
BASE = ROOT / "results_all/s1_ehrshot/batch_0_19/Readmission30d"
PROMPTS = {
    "A_top10": BASE / "outcome_codex_gpt55_D_trace_A_top10_repLR500/prompts/prompts_test500.jsonl",
    "B_top30": BASE / "outcome_codex_gpt55_D_trace_B_top30_repLR500/prompts/prompts_test500.jsonl",
    "A_top10_2000": BASE / "outcome_codex_gpt55_D_trace_A_top10_repLR2000/prompts/prompts_test2000.jsonl",
    "B_top30_2000": BASE / "outcome_codex_gpt55_D_trace_B_top30_repLR2000/prompts/prompts_test2000.jsonl",
    "ICU_A_top10": ROOT / "results_all/s1_ehrshot/batch_0_19/ICUTransfer/outcome_codex_gpt55_D_trace_A_top10_repLR500/prompts/prompts_test500.jsonl",
    "ICU_B_top30": ROOT / "results_all/s1_ehrshot/batch_0_19/ICUTransfer/outcome_codex_gpt55_D_trace_B_top30_repLR500/prompts/prompts_test500.jsonl",
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--arm", required=True, choices=sorted(PROMPTS))
    p.add_argument("--out-dir", type=Path, default=ROOT / "paper/research/analyses/readmission_trace_prompt_residual_v1")
    p.add_argument("--prompt-path", type=Path, default=None)
    p.add_argument("--num-shards", type=int, default=10)
    p.add_argument("--shard-index", type=int, default=0)
    p.add_argument("--model", default="gpt-5.5")
    p.add_argument("--backend", choices=["codex", "local_gemma4"], default="codex")
    p.add_argument("--model-path", default="/path/to/workspace/hf_models/Gemma-4-26B-A4B-it")
    p.add_argument("--device-map", default="single", help="single or a transformers device_map value such as auto")
    p.add_argument("--max-new-tokens", type=int, default=768)
    p.add_argument("--max-input-tokens", type=int, default=8192)
    p.add_argument(
        "--mode",
        choices=[
            "residual",
            "prob",
            "logit_probability",
            "binary_token_logits",
            "evidence_story",
            "binary_decision",
            "story_binary_token_logits",
        ],
        default="residual",
        help="residual: structured JSON; prob: generated p(1); logit_probability: generated logit then sigmoid; binary_token_logits: next-token softmax over 0/1; evidence_story: GPT attribution-document evidence synthesis; binary_decision: GPT hard 0/1; story_binary_token_logits: local 0/1 logits after GPT story",
    )
    p.add_argument("--story-root", type=Path, default=None, help="Root containing evidence_story raw outputs for story_binary_token_logits")
    p.add_argument("--codex-bin", default=None)
    p.add_argument("--timeout", type=int, default=360)
    p.add_argument("--delay", type=float, default=0.2)
    return p.parse_args()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def find_codex_bin() -> str:
    if os.environ.get("CODEX_BIN") and Path(os.environ["CODEX_BIN"]).exists():
        return os.environ["CODEX_BIN"]
    matches = sorted(glob.glob("<LOCAL_HOME>/.vscode-server/extensions/openai.chatgpt-*/bin/linux-x86_64/codex"))
    if matches:
        return matches[-1]
    found = shutil.which("codex")
    if found:
        return found
    raise RuntimeError("codex CLI not found")


def extract_response(stdout: str) -> str:
    m = re.search(r"\ncodex\n(.+?)\ntokens used\n", stdout, re.DOTALL)
    if m:
        return m.group(1).strip()
    parts = stdout.split("--------")
    if len(parts) > 1:
        return parts[-1].strip()
    return stdout.strip()


def call_codex(codex_bin: str, prompt: str, model: str, timeout: int) -> tuple[str, str, int]:
    cmd = [
        codex_bin,
        "exec",
        "--full-auto",
        "--skip-git-repo-check",
        "-C",
        str(ROOT),
        "-m",
        model,
        "-",
    ]
    try:
        r = subprocess.run(cmd, input=prompt, text=True, capture_output=True, timeout=timeout)
        return extract_response(r.stdout), r.stderr, int(r.returncode)
    except subprocess.TimeoutExpired:
        return "", "TIMEOUT", 124




class LocalGemma4:
    def __init__(self, model_path: str, max_new_tokens: int, max_input_tokens: int, device_map: str = "single") -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.max_new_tokens = max_new_tokens
        self.max_input_tokens = max_input_tokens
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        if self.device.type == "cuda":
            torch.cuda.set_device(0)
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path, trust_remote_code=True, local_files_only=True
        )
        self.tokenizer.pad_token_id = self.tokenizer.pad_token_id or self.tokenizer.eos_token_id
        dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
        load_kwargs = dict(
            trust_remote_code=True,
            local_files_only=True,
            torch_dtype=dtype,
        )
        if device_map != "single":
            load_kwargs["device_map"] = device_map
            load_kwargs["low_cpu_mem_usage"] = True
            self.model = AutoModelForCausalLM.from_pretrained(model_path, **load_kwargs)
        else:
            self.model = AutoModelForCausalLM.from_pretrained(model_path, **load_kwargs).to(self.device)
        self.model.eval()

    def __call__(self, prompt: str) -> tuple[str, str, int]:
        messages = [
            {"role": "system", "content": "You are an experienced clinical outcome predictor. Return only the requested output."},
            {"role": "user", "content": prompt},
        ]
        try:
            text_prompt = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=True,
            )
        except TypeError:
            text_prompt = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        enc = self.tokenizer(
            text_prompt,
            return_tensors="pt",
            truncation=True,
            max_length=self.max_input_tokens,
        )
        enc = {k: v.to(self.device) for k, v in enc.items()}
        with self.torch.inference_mode():
            gen = self.model.generate(
                **enc,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
            )
        gen_ids = gen[0][enc["input_ids"].shape[1]:]
        text_with_special = self.tokenizer.decode(gen_ids, skip_special_tokens=False)
        text_clean = self.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        final_text = text_clean
        m_split = re.search(r"<\|channel\|?>thought(.*?)<channel\|?>", text_with_special, re.S)
        if m_split:
            final_text = text_with_special[m_split.end():].strip()
        elif "```json" in text_clean:
            final_text = text_clean[text_clean.find("```json"):].strip()
        return final_text, "", 0

    def binary_token_probability(self, prompt: str) -> tuple[float, dict[str, float]]:
        messages = [
            {"role": "system", "content": "You are an experienced clinical outcome predictor. Return only the requested output."},
            {"role": "user", "content": prompt},
        ]
        try:
            text_prompt = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            text_prompt = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        enc = self.tokenizer(
            text_prompt,
            return_tensors="pt",
            truncation=True,
            max_length=self.max_input_tokens,
        )
        enc = {k: v.to(self.device) for k, v in enc.items()}
        tok0 = self.tokenizer.encode("0", add_special_tokens=False)[0]
        tok1 = self.tokenizer.encode("1", add_special_tokens=False)[0]
        with self.torch.inference_mode():
            out = self.model(**enc)
        logits = out.logits[0, -1, :]
        pair = logits[self.torch.tensor([tok0, tok1], device=logits.device)]
        probs = self.torch.softmax(pair, dim=0)
        return float(probs[1].detach().cpu()), {
            "logit_0": float(pair[0].detach().cpu()),
            "logit_1": float(pair[1].detach().cpu()),
            "token_0": float(tok0),
            "token_1": float(tok1),
        }


def parse_lr(prompt: str) -> float:
    m = re.search(r"CLMBR\+LR predicted risk for this patient:\s*([0-9.]+)", prompt)
    if not m:
        raise ValueError("missing LR risk")
    return float(m.group(1))


def parse_vote(prompt: str) -> float:
    vals = [int(x) for x in re.findall(r"Known outcome:\s*([01])", prompt)]
    if not vals:
        return 0.5
    return sum(vals) / len(vals)


def parse_probability(text: str, mode: str) -> tuple[float, float]:
    nums = re.findall(r"[-+]?(?:\d+\.\d+|\d+)(?:[eE][-+]?\d+)?", text)
    if not nums:
        return 0.0, 0.5
    try:
        raw = float(nums[0])
    except ValueError:
        return 0.0, 0.5
    if mode == "logit_probability":
        return raw, float(1.0 / (1.0 + math.exp(-raw)))
    if raw > 1.0:
        raw = raw / 100.0
    return raw, float(max(0.0, min(1.0, raw)))


def parse_decision(text: str) -> dict[str, Any]:
    fallback = {
        "attr_only": {"direction": "no_change", "strength": 0.0, "confidence": 0.0, "support": 0.0, "rationale": "parse_fallback"},
        "doc_only": {"direction": "no_change", "strength": 0.0, "confidence": 0.0, "support": 0.0, "rationale": "parse_fallback"},
        "attr_doc_interaction": {"direction": "no_change", "strength": 0.0, "confidence": 0.0, "support": 0.0, "rationale": "parse_fallback"},
    }
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if not m:
        return fallback
    try:
        obj = json.loads(m.group(0))
    except Exception:
        return fallback
    out: dict[str, Any] = {}
    for key in fallback:
        rec = obj.get(key) if isinstance(obj, dict) else None
        if not isinstance(rec, dict):
            out[key] = fallback[key]
            continue
        direction = str(rec.get("direction", "no_change")).lower()
        if direction not in {"increase", "decrease", "no_change"}:
            direction = "no_change"
        cleaned = {"direction": direction}
        for k in ["strength", "confidence", "support"]:
            try:
                cleaned[k] = max(0.0, min(1.0, float(rec.get(k, 0.0))))
            except (TypeError, ValueError):
                cleaned[k] = 0.0
        cleaned["rationale"] = str(rec.get("rationale", ""))[:700]
        out[key] = cleaned
    for k in ["positive_channel_strength", "negative_channel_strength", "history_relevance", "current_doc_alignment"]:
        try:
            out[k] = max(0.0, min(1.0, float(obj.get(k, 0.0))))
        except Exception:
            out[k] = 0.0
    return out


def parse_binary_decision(text: str) -> int:
    m = re.search(r"\{[^{}]*\"decision\"\s*:\s*([01])\b[^{}]*\}", text)
    if m:
        return int(m.group(1))
    m = re.search(r"\bdecision\b\s*[:=]\s*([01])\b", text, re.I)
    if m:
        return int(m.group(1))
    m = re.search(r"^\s*([01])\s*$", text)
    if m:
        return int(m.group(1))
    # Conservative fallback keeps failed parses from masquerading as model confidence.
    return 0


def compact_json_or_text(text: str, max_chars: int = 4500) -> str:
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if m:
        try:
            return json.dumps(json.loads(m.group(0)), ensure_ascii=False)
        except Exception:
            pass
    text = re.sub(r"\s+", " ", text).strip()
    return text[:max_chars]


def residual_prompt(original: str) -> str:
    head = original.split("============================================================\n# YOUR TASK", 1)[0]
    return (
        head
        + "============================================================\n"
        + "# YOUR TASK: ATTRIBUTION-DOCUMENT RESIDUAL JUDGE\n"
        + "============================================================\n"
        + "Do NOT predict readmission probability from scratch. CLMBR+LR is the primary risk prior.\n"
        + "Your task is to decide whether the trace-selected evidence supports a small bounded correction to the CLMBR+LR logit.\n\n"
        + "Make three separate judgments:\n"
        + "1. attr_only: use the query/candidate trace attributors and candidate outcomes. Ignore clinical histories except for term disambiguation.\n"
        + "2. doc_only: use the query document, candidate compact clinical histories, and candidate outcomes. Ignore trace overlap scores except for knowing candidates were selected as similar.\n"
        + "3. attr_doc_interaction: require an organic story where attributors identify the risk/protective signal and documents verify whether that signal is active/relevant for this admission.\n\n"
        + "Direction means correction relative to CLMBR+LR: increase, decrease, or no_change.\n"
        + "Strength/confidence/support are 0 to 1. Use no_change when evidence is contradictory, merely repeats the LR prior, or does not justify moving the logit.\n"
        + "Consider positive and negative evidence separately: outcome-1 cases can support increasing risk only if their attributor/document story matches the query; outcome-0 cases can support decreasing risk only if their protective/lower-risk story matches the query.\n\n"
        + "Return ONLY valid JSON with this schema:\n"
        + "{\\n"
        + '  "positive_channel_strength": 0.0,\\n'
        + '  "negative_channel_strength": 0.0,\\n'
        + '  "history_relevance": 0.0,\\n'
        + '  "current_doc_alignment": 0.0,\\n'
        + '  "attr_only": {"direction": "increase|decrease|no_change", "strength": 0.0, "confidence": 0.0, "support": 0.0, "rationale": "short"},\\n'
        + '  "doc_only": {"direction": "increase|decrease|no_change", "strength": 0.0, "confidence": 0.0, "support": 0.0, "rationale": "short"},\\n'
        + '  "attr_doc_interaction": {"direction": "increase|decrease|no_change", "strength": 0.0, "confidence": 0.0, "support": 0.0, "rationale": "short"}\\n'
        + "}\\n"
    )


def evidence_story_prompt(original: str) -> str:
    head = original.split("============================================================\n# YOUR TASK", 1)[0]
    return (
        head
        + "============================================================\n"
        + "# YOUR TASK: ATTRIBUTOR-LED EVIDENCE STORY AND DOCUMENT VERIFIER\n"
        + "============================================================\n"
        + "Do NOT output a probability and do NOT make the final calibrated prediction.\n"
        + "CLMBR+LR is the same-model prior. Your job is to convert the trace-selected evidence into a compact, auditable evidence story for a later binary scorer.\n\n"
        + "Use the trace attributors as the primary signals. Use patient documents only as verifiers: decide whether the current admission document makes the long/short history signal clinically active, irrelevant, contradicted, or noisy.\n\n"
        + "Analyze positive and negative channels separately:\n"
        + "- positive_evidence_story: outcome-1 neighbors and risk-increasing attributors that should increase concern for the task's positive outcome.\n"
        + "- negative_evidence_story: outcome-0 neighbors and risk-decreasing/protective attributors that should decrease concern for the task's positive outcome.\n"
        + "- history_relevance: whether remote factors should be recalled for this admission.\n"
        + "- recent_vs_remote: whether recent factors agree with or contradict remote factors.\n"
        + "- document_verification: how the current patient document verifies or rejects the attributor story.\n"
        + "- conflict: key contradictions and uncertainty.\n\n"
        + "Return ONLY valid JSON with this schema:\n"
        + "{\n"
        + '  "positive_evidence_story": "short evidence story",\n'
        + '  "negative_evidence_story": "short evidence story",\n'
        + '  "document_verification": "short verifier conclusion",\n'
        + '  "history_relevance": "high|medium|low",\n'
        + '  "recent_vs_remote": "aligned|conflicting|mostly_recent|mostly_remote|unclear",\n'
        + '  "positive_channel_strength": 0.0,\n'
        + '  "negative_channel_strength": 0.0,\n'
        + '  "current_doc_alignment": 0.0,\n'
        + '  "conflict": "short conflict statement",\n'
        + '  "leaning": "0|1|unclear",\n'
        + '  "final_binary_rationale": "one concise paragraph, no probability"\n'
        + "}\n"
    )


def direct_probability_prompt(original: str, output_logit: bool = False) -> str:
    head = original.split("============================================================\n# YOUR TASK", 1)[0]
    target = "a real-valued logit for readmission risk" if output_logit else "a probability in [0,1] for readmission risk"
    return (
        head
        + "============================================================\n"
        + "# YOUR TASK: DIRECT READMISSION RISK SCORE\n"
        + "============================================================\n"
        + "Do NOT predict from scratch with verbose explanation.\n"
        + "Use the provided query patient and candidate evidence only to output one score.\n\n"
        + f"Return only one {target}. No JSON.\n"
        + "Use a numeric value only (e.g., 0.42 or -0.3 if logit requested).\n"
    )


def binary_decision_prompt(original: str) -> str:
    head = original.split("============================================================\n# YOUR TASK", 1)[0]
    return (
        head
        + "============================================================\n"
        + "# YOUR TASK: HARD BINARY OUTCOME DECISION\n"
        + "============================================================\n"
        + "Use the CLMBR+LR prior, trace attributors, similar-patient outcomes, and current patient document.\n"
        + "Make a hard clinical decision for the task's positive outcome. Do not output a probability.\n"
        + 'Return ONLY valid JSON: {"decision": 0} or {"decision": 1}.\n'
    )


def story_binary_token_prompt(original: str, story_text: str) -> str:
    head = original.split("============================================================\n# YOUR TASK", 1)[0]
    return (
        head
        + "============================================================\n"
        + "# GPT ATTRIBUTOR-LED EVIDENCE STORY\n"
        + "============================================================\n"
        + compact_json_or_text(story_text)
        + "\n\n"
        + "============================================================\n"
        + "# YOUR TASK: BINARY OUTCOME TOKEN\n"
        + "============================================================\n"
        + "Use the current patient, trace-selected evidence, and GPT evidence story. Decide whether the patient has the task's positive outcome.\n"
        + "Answer with exactly one token: 0 for negative outcome, 1 for positive outcome.\n"
    )


def build_prompt(original: str, mode: str, story_text: str = "") -> str:
    if mode == "residual":
        return residual_prompt(original)
    if mode == "evidence_story":
        return evidence_story_prompt(original)
    if mode == "binary_decision":
        return binary_decision_prompt(original)
    if mode == "story_binary_token_logits":
        return story_binary_token_prompt(original, story_text)
    if mode == "binary_token_logits":
        head = original.split("============================================================\n# YOUR TASK", 1)[0]
        return (
            head
            + "============================================================\n"
            + "# YOUR TASK: BINARY OUTCOME TOKEN\n"
            + "============================================================\n"
            + "Use the current patient and similar-patient evidence. Decide whether the patient has the task's positive outcome.\n"
            + "Answer with exactly one token: 0 for negative outcome, 1 for positive outcome.\n"
        )
    return direct_probability_prompt(original, output_logit=(mode == "logit_probability"))


def load_story_map(story_root: Path | None, arm: str) -> dict[int, str]:
    if story_root is None:
        return {}
    rows: dict[int, str] = {}
    raw_dir = story_root / arm / "raw"
    for path in sorted(raw_dir.glob("trace_prompt_residual_judge.shard_*of*.jsonl")):
        with path.open(errors="ignore") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                rows[int(rec["query_index"])] = str(rec.get("response", ""))
    return rows


def main() -> None:
    args = parse_args()
    codex_bin = args.codex_bin or find_codex_bin() if args.backend == "codex" else None
    local_model = LocalGemma4(args.model_path, args.max_new_tokens, args.max_input_tokens, args.device_map) if args.backend == "local_gemma4" else None
    prompt_path = args.prompt_path or PROMPTS[args.arm]
    rows = sorted(read_jsonl(prompt_path), key=lambda r: int(r["index"]))
    shard_rows = rows[args.shard_index * len(rows) // args.num_shards:(args.shard_index + 1) * len(rows) // args.num_shards]
    story_map = load_story_map(args.story_root, args.arm) if args.mode == "story_binary_token_logits" else {}

    raw_dir = args.out_dir / args.arm / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    out_path = raw_dir / f"trace_prompt_residual_judge.shard_{args.shard_index}of{args.num_shards}.jsonl"

    done: set[int] = set()
    if out_path.exists():
        for line in out_path.read_text().splitlines():
            if line.strip():
                done.add(int(json.loads(line)["query_index"]))

    with out_path.open("a") as out:
        for r in shard_rows:
            qidx = int(r["index"])
            if qidx in done:
                continue

            prompt = r["user_prompt"]
            built_prompt = build_prompt(prompt, args.mode, story_map.get(qidx, ""))
            token_logit_info = None
            if args.mode in {"binary_token_logits", "story_binary_token_logits"}:
                if args.backend != "local_gemma4":
                    raise RuntimeError(f"{args.mode} requires --backend local_gemma4")
                assert local_model is not None
                prob, token_logit_info = local_model.binary_token_probability(built_prompt)
                text, stderr, rc = f"binary_token_prob={prob:.8f}", "", 0
            elif args.backend == "local_gemma4":
                assert local_model is not None
                text, stderr, rc = local_model(built_prompt)
            else:
                assert codex_bin is not None
                text, stderr, rc = call_codex(codex_bin, built_prompt, args.model, args.timeout)

            record: dict[str, Any] = {
                "task": str(r.get("task", "Readmission30d")),
                "arm": args.arm,
                "query_index": qidx,
                "patient_id": int(r["patient_id"]),
                "encounter_id": int(r["encounter_id"]),
                "gold": int(r["gold"]),
                "q_lr_prob": parse_lr(prompt),
                "vote": parse_vote(prompt),
                "mode": args.mode,
                "backend": args.backend,
                "model_path": args.model_path if args.backend == "local_gemma4" else args.model,
                "device_map": args.device_map if args.backend == "local_gemma4" else "",
                "returncode": rc,
                "response": text,
                "stderr_tail": stderr[-1000:],
            }
            if args.mode == "residual":
                record["decision"] = parse_decision(text)
            elif args.mode == "evidence_story":
                record["story_compact"] = compact_json_or_text(text)
            elif args.mode == "binary_decision":
                dec = parse_binary_decision(text)
                record["decision"] = dec
                record["raw_llm_output"] = dec
                record["llm_prob"] = float(dec)
            elif args.mode in {"binary_token_logits", "story_binary_token_logits"}:
                prob = float(text.split("=")[-1])
                record["raw_llm_output"] = prob
                record["llm_prob"] = prob
                record["token_logit_info"] = token_logit_info or {}
            else:
                raw, prob = parse_probability(text, args.mode)
                record["raw_llm_output"] = raw
                record["llm_prob"] = prob

            out.write(json.dumps(record) + "\n")
            out.flush()
            print(f"[trace_residual] arm={args.arm} query={qidx} rc={rc}", flush=True)

            if args.delay > 0:
                time.sleep(args.delay)


if __name__ == "__main__":
    main()
