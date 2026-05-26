#!/usr/bin/env python3
"""
Single-GPU Gemma4 thinking + probability + short-thinking + **PubMed live tool**
(Plan C / option c).

The model is given a `search_pubmed(query)` function via chat template tools.
During its thinking it may call the tool up to MAX_ROUNDS times; we execute
each call against NCBI E-utilities (with a persistent on-disk cache) and
feed the abstracts back as a tool message. When the model stops calling the
tool, we parse the final `{"probability": 0.X}` JSON.

Slice with --val-range / --test-range. Chunks named by absolute indices so
multiple jobs can share the predictions/ directory.
"""
from __future__ import annotations
import argparse, csv, hashlib, json, os, re, random, time
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
import requests
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

TASK_LABELS = {
    "InHospitalMortality": ("no in-hospital death", "in-hospital death"),
    "LongLengthOfStay": ("not long length of stay", "long length of stay"),
    "Readmission30d": ("no 30-day readmission", "30-day readmission"),
    "ICUTransfer": ("no ICU transfer", "ICU transfer"),
}
SYSTEM_PROMPT = (
    "You are an experienced clinical outcome predictor with access to a PubMed "
    "literature search tool. Use it when external evidence would meaningfully "
    "sharpen your prediction. Return strict JSON only."
)
TOOLS = [{
    "type": "function",
    "function": {
        "name": "search_pubmed",
        "description": (
            "Search PubMed for biomedical literature abstracts. "
            "Use short, focused queries (5-10 words) about a diagnosis, "
            "treatment, or outcome. Returns up to 2 top abstracts."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": (
                        "Search query, e.g. 'acute kidney injury length of stay'."
                    ),
                }
            },
            "required": ["query"],
        },
    },
}]
NCBI_BASE = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"


# ───────────────────────── argument parsing ─────────────────────────
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--input-jsonl", type=Path, required=True)
    p.add_argument("--run-root", type=Path, required=True)
    p.add_argument("--top-k", type=int, default=5, help="CLMBR k-NN neighbours")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--model-path",
        type=str,
        default="/path/to/workspace/hf_models/Gemma-4-26B-A4B-it",
    )
    p.add_argument("--chunk-size", type=int, default=100)
    p.add_argument("--max-new-tokens", type=int, default=1024)
    p.add_argument("--val-range", type=str, default="0:-1")
    p.add_argument("--test-range", type=str, default="0:-1")
    p.add_argument("--max-rounds", type=int, default=3,
                   help="Max tool-call rounds per sample")
    p.add_argument("--pubmed-per-query", type=int, default=2,
                   help="Top-N abstracts returned per query")
    p.add_argument("--pubmed-abstract-chars", type=int, default=500)
    p.add_argument(
        "--pubmed-cache",
        type=Path,
        default=Path("/path/to/project/results_all/"
                     "pubmed_cache/pubmed_cache.jsonl"),
    )
    return p.parse_args()


def parse_range(spec, full_len):
    a, b = spec.split(":")
    a = int(a); b = full_len if int(b) < 0 else int(b)
    return max(0, a), min(full_len, b)


# ───────────────────────── helpers ─────────────────────────
def meta(r):
    return r.get("metadata") or {}


def infer_task(rows):
    keys = list((rows[0].get("labels") or {}).keys())
    if len(keys) != 1:
        raise ValueError(keys)
    return keys[0]


def extract_summary(doc, max_chars=1200):
    return str(doc)[:max_chars]


_PROBA_KEY_RE = re.compile(r'"?probability"?\s*[:=]\s*([0-9]*\.?[0-9]+)', re.I)
_LABEL_KEY_RE = re.compile(r'"?label"?\s*[:=]\s*([01])')


def parse_proba_resp(text):
    matches = list(re.finditer(r"\{[^{}]*\}", text, re.S))
    for m in reversed(matches):
        try:
            obj = json.loads(m.group(0))
        except Exception:
            continue
        if "probability" in obj:
            try:
                p = float(obj["probability"])
                if 0.0 <= p <= 1.0:
                    return p, "ok"
            except Exception:
                pass
        if "label" in obj:
            try:
                lab = int(obj["label"])
                if lab in (0, 1):
                    return float(lab), "ok_label_only"
            except Exception:
                pass
    pm = _PROBA_KEY_RE.search(text)
    if pm:
        try:
            p = float(pm.group(1))
            if 0.0 <= p <= 1.0:
                return p, "regex_proba"
        except Exception:
            pass
    lm = _LABEL_KEY_RE.search(text)
    if lm:
        try:
            return float(int(lm.group(1))), "regex_label"
        except Exception:
            pass
    return None, "parse_failed"


# Gemma4 native tool-call format (from its chat_template):
#   <|tool_call>call:FUNCTION_NAME{key:<|"|>value<|"|>, key2:<|"|>value2<|"|>}<tool_call|>
_GEMMA_TOOL_CALL_RE = re.compile(
    r"<\|tool_call>\s*call:\s*([A-Za-z_][\w\.]*)\s*\{(.*?)\}\s*<tool_call\|>",
    re.S,
)
_GEMMA_ARG_RE = re.compile(r'(\w+)\s*:\s*<\|"\|>(.*?)<\|"\|>', re.S)
# Fallback: tolerate JSON-style tool_call (some checkpoints / formats)
_JSON_TOOL_CALL_RE = re.compile(r"<tool_call\|?>\s*(\{.*?\})", re.S)
_JSON_TOOL_CALL_RE2 = re.compile(r"```tool_call\s*(\{.*?\})\s*```", re.S)


def parse_tool_call(text):
    """Return (function_name, arg_dict) or (None, None)."""
    # 1) Native Gemma4 format
    m = _GEMMA_TOOL_CALL_RE.search(text)
    if m:
        name = m.group(1)
        args_block = m.group(2)
        args = {}
        for am in _GEMMA_ARG_RE.finditer(args_block):
            args[am.group(1)] = am.group(2).strip()
        if args:
            return name, args
        # If arg parse failed, still return name with empty args so caller can recover
        return name, {}

    # 2) JSON fallback
    for rx in (_JSON_TOOL_CALL_RE, _JSON_TOOL_CALL_RE2):
        m = rx.search(text)
        if not m:
            continue
        try:
            obj = json.loads(m.group(1))
        except Exception:
            continue
        name = obj.get("name")
        args = obj.get("arguments") or obj.get("args") or {}
        if isinstance(args, dict):
            return name, args
    return None, None


def build_user(task, neg, pos, current_summary, nb_txt):
    return (
        f"# Task\nClinical Outcome Prediction: {task}\n\n"
        f"# Label Definition\n0 = {neg}\n1 = {pos}\n\n"
        f"# Current Patient\n{current_summary}\n\n"
        f"# Similar Patients from Database\n{nb_txt}\n\n"
        "# Required Action: Evidence Search\n"
        "Before answering, you MUST invoke the `search_pubmed` tool at least\n"
        "once. Use a short focused query (5-10 words) naming the decisive\n"
        "clinical concept (a diagnosis, drug, or procedure) together with the\n"
        "outcome keyword. You may call the tool up to 3 times if that\n"
        "sharpens your prediction. Use the tool_call channel exactly as the\n"
        "system has declared it.\n\n"
        f"Useful starter query for this task: \"{pos} risk factors\"\n\n"
        "# Reasoning Constraints\n"
        "- Reason concisely. Limit your thinking to at most 4 sentences total.\n"
        "- Do NOT list each similar patient's features individually; only mention\n"
        "  the 1-2 most decisive ones.\n"
        "- Integrate the PubMed evidence you retrieved into your clinical\n"
        "  reasoning about this patient.\n"
        "- Focus on whether the current patient's clinical picture suggests "
        f"{pos}.\n\n"
        "# Response Format\n"
        "After tool calls and reasoning, output ONLY valid JSON with one key:\n"
        f"probability, a real number in [0.0, 1.0] representing your\n"
        f"estimated probability that the outcome is {pos}.\n"
        'Example: {"probability": 0.73}'
    )


# ───────────────────────── PubMed tool ─────────────────────────
class PubMedClient:
    def __init__(self, api_key: str, cache_path: Path,
                 per_query: int, abstract_chars: int):
        self.api_key = api_key
        self.per_query = per_query
        self.abstract_chars = abstract_chars
        self.cache_path = cache_path
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache: dict[str, str] = {}
        if cache_path.exists():
            with cache_path.open() as f:
                for line in f:
                    try:
                        obj = json.loads(line)
                        self.cache[obj["key"]] = obj["result"]
                    except Exception:
                        continue
        print(f"[pubmed] cache loaded: {len(self.cache)} entries", flush=True)

    def _cache_key(self, query: str) -> str:
        norm = " ".join((query or "").strip().lower().split())
        return (
            f"n={self.per_query}|c={self.abstract_chars}|"
            + hashlib.sha1(norm.encode()).hexdigest()
        )

    def _save_cache_entry(self, key: str, result: str):
        with self.cache_path.open("a") as f:
            f.write(json.dumps({"key": key, "result": result},
                               ensure_ascii=False) + "\n")

    def search(self, query: str) -> str:
        key = self._cache_key(query)
        if key in self.cache:
            return self.cache[key]
        if not query or not isinstance(query, str):
            return "No query provided."
        try:
            # esearch
            r = requests.get(
                f"{NCBI_BASE}/esearch.fcgi",
                params={
                    "db": "pubmed",
                    "term": query,
                    "retmax": self.per_query,
                    "retmode": "json",
                    "api_key": self.api_key,
                },
                timeout=15,
            )
            r.raise_for_status()
            pmids = r.json()["esearchresult"]["idlist"]
            if not pmids:
                out = f"No PubMed results for '{query}'."
                self.cache[key] = out
                self._save_cache_entry(key, out)
                return out
            # efetch
            r2 = requests.get(
                f"{NCBI_BASE}/efetch.fcgi",
                params={
                    "db": "pubmed",
                    "id": ",".join(pmids),
                    "rettype": "abstract",
                    "retmode": "xml",
                    "api_key": self.api_key,
                },
                timeout=30,
            )
            r2.raise_for_status()
            root = ET.fromstring(r2.text)
            parts = []
            for art in root.findall(".//PubmedArticle"):
                title = (art.findtext(".//ArticleTitle") or "").strip()
                # AbstractText may be split across multiple sub-elements
                abs_nodes = art.findall(".//Abstract/AbstractText")
                abs_text = " ".join([(n.text or "").strip() for n in abs_nodes])
                abs_text = abs_text[: self.abstract_chars]
                parts.append(f"Title: {title}\nAbstract: {abs_text}")
            out = "\n\n---\n\n".join(parts) if parts else "No abstracts parsed."
            self.cache[key] = out
            self._save_cache_entry(key, out)
            time.sleep(0.05)
            return out
        except Exception as e:
            err = f"PubMed search error: {e}"
            return err


def select_threshold(y, s):
    best_t, best_f1 = 0.5, -1
    for t in np.arange(0.05, 0.96, 0.05):
        pred = (s >= t).astype(int)
        tp = ((pred == 1) & (y == 1)).sum()
        fp = ((pred == 1) & (y == 0)).sum()
        fn = ((pred == 0) & (y == 1)).sum()
        p = tp / max(tp + fp, 1)
        r = tp / max(tp + fn, 1)
        f = 2 * p * r / (p + r) if p + r > 0 else 0
        if f > best_f1:
            best_f1, best_t = f, float(t)
    return best_t


def metrics(y, s, thr):
    from sklearn.metrics import roc_auc_score, average_precision_score, f1_score
    pred = (s >= thr).astype(int)
    auroc = float(roc_auc_score(y, s)) if len(np.unique(y)) > 1 else None
    auprc = (
        float(average_precision_score(y, s)) if len(np.unique(y)) > 1 else None
    )
    f1val = float(f1_score(y, pred, zero_division=0))
    return auroc, auprc, f1val


# ───────────────────────── main ─────────────────────────
def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    api_key = os.environ.get("NCBI_API_KEY", "")
    if not api_key:
        print("WARNING: NCBI_API_KEY not set; will hit unauthenticated rate limits",
              flush=True)

    args.run_root.mkdir(parents=True, exist_ok=True)
    pred_dir = args.run_root / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)

    rows = [json.loads(line) for line in args.input_jsonl.open() if line.strip()]
    task = infer_task(rows)
    neg, pos = TASK_LABELS[task]

    train = [r for r in rows if meta(r).get("split") == "train"]
    val   = [r for r in rows if meta(r).get("split") == "val"]
    test  = [r for r in rows if meta(r).get("split") == "test"]
    val_a, val_b   = parse_range(args.val_range,  len(val))
    test_a, test_b = parse_range(args.test_range, len(test))
    print(f"Slice: val[{val_a}:{val_b}]  test[{test_a}:{test_b}]  "
          f"(full sizes val={len(val)} test={len(test)})", flush=True)

    train_emb = np.asarray(
        [r["history_clmbr_embedding"] for r in train], dtype=np.float32
    )
    train_emb = train_emb / np.maximum(
        np.linalg.norm(train_emb, axis=1, keepdims=True), 1e-8
    )

    def topk_neighbours(qe):
        q = qe / max(np.linalg.norm(qe), 1e-8)
        sims = train_emb @ q
        idx = np.argpartition(-sims, args.top_k)[: args.top_k]
        idx = idx[np.argsort(-sims[idx])]
        return [train[int(j)] for j in idx.tolist()], sims[idx].tolist()

    pubmed = PubMedClient(
        api_key=api_key,
        cache_path=args.pubmed_cache,
        per_query=args.pubmed_per_query,
        abstract_chars=args.pubmed_abstract_chars,
    )

    if val_b > val_a or test_b > test_a:
        device = torch.device("cuda:0")
        torch.cuda.set_device(0)
        tok = AutoTokenizer.from_pretrained(
            args.model_path, trust_remote_code=True, local_files_only=True
        )
        tok.pad_token_id = tok.pad_token_id or tok.eos_token_id
        model = AutoModelForCausalLM.from_pretrained(
            args.model_path,
            trust_remote_code=True,
            local_files_only=True,
            torch_dtype=torch.bfloat16,
        ).to(device)
        model.eval()
        tok0 = tok.encode("0", add_special_tokens=False)[0]
        tok1 = tok.encode("1", add_special_tokens=False)[0]
    else:
        print("Empty slice; skipping inference.", flush=True)
        return

    mode_tag = "thinking_proba_short_pubmed"

    def run_one_sample(r, idx_abs: int):
        nb_rows, nb_scores = topk_neighbours(
            np.asarray(r["history_clmbr_embedding"], dtype=np.float32)
        )
        nb_parts = []
        for j, (n, s) in enumerate(zip(nb_rows, nb_scores)):
            n_label = list(n.get("labels", {}).values())[0]
            n_outcome = pos if n_label == 1 else neg
            nb_parts.append(
                f"Patient {j+1} (similarity: {s:.3f}):\n"
                f"{extract_summary(n.get('history_document',''), 800)}\n"
                f"Outcome: {n_outcome} ({n_label})"
            )
        nb_txt = "\n\n".join(nb_parts)
        user = build_user(
            task, neg, pos,
            extract_summary(r.get("history_document", ""), 1200),
            nb_txt,
        )
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user},
        ]

        # multi-turn tool loop
        tool_calls_log: list[dict] = []
        rounds_used = 0
        proba_val = None
        status_tag = "no_final_answer"
        last_text = ""
        last_text_with_special = ""
        prompt_tail_score = 0.5

        for rnd in range(args.max_rounds + 1):  # +1 final answer round
            try:
                pt = tok.apply_chat_template(
                    messages,
                    tools=TOOLS,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=True,
                )
            except Exception as e:
                # if tools + thinking breaks the template for some reason, fall back
                pt = tok.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=True,
                )
            enc = tok(pt, return_tensors="pt", truncation=True, max_length=8192)
            enc = {k: v.to(device) for k, v in enc.items()}

            with torch.inference_mode():
                # prompt-tail logit (for Plan-A-compatible fallback)
                if rnd == 0:
                    outm = model(**enc)
                    logits_p = outm.logits[0, -1, :]
                    probs_p = torch.softmax(
                        logits_p[
                            torch.tensor([tok0, tok1], device=logits_p.device)
                        ],
                        dim=0,
                    )
                    prompt_tail_score = float(probs_p[1].cpu())
                gen_out = model.generate(
                    **enc,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=False,
                )
            gen_ids = gen_out[0][enc["input_ids"].shape[1] :]
            text_with_special = tok.decode(gen_ids, skip_special_tokens=False)
            text_clean = tok.decode(gen_ids, skip_special_tokens=True)
            last_text = text_clean
            last_text_with_special = text_with_special

            name, tool_args = parse_tool_call(text_with_special)
            if name == "search_pubmed" and rnd < args.max_rounds:
                query = str(tool_args.get("query", "")).strip()
                result = pubmed.search(query)
                tool_calls_log.append({
                    "round": rnd + 1, "query": query,
                    "result_chars": len(result),
                })
                rounds_used = rnd + 1
                # Append in Gemma4-template format: assistant carries tool_calls,
                # then a separate tool message carries tool_responses. Chat
                # template will re-render them as <|tool_call>call:...<tool_call|>
                # and <|tool_response>...<tool_response|>.
                messages.append({
                    "role": "assistant",
                    "tool_calls": [{
                        "function": {
                            "name": "search_pubmed",
                            "arguments": {"query": query},
                        }
                    }],
                })
                messages.append({
                    "role": "tool",
                    "tool_responses": [{"response": result}],
                })
                continue

            # final answer attempt
            proba_val, status_tag = parse_proba_resp(text_with_special)
            rounds_used = rnd + 1
            break

        if proba_val is None:
            proba_val = prompt_tail_score
            score_source = "prompt_tail_fallback"
        else:
            score_source = status_tag

        # try to isolate the last assistant thinking block for diagnostics
        thinking_txt = ""
        m_split = re.search(
            r"<\|channel\|?>thought(.*?)<channel\|?>",
            last_text_with_special, re.S,
        )
        if m_split:
            thinking_txt = m_split.group(1).strip()

        gold = list(r.get("labels", {}).values())[0]
        return {
            "index": idx_abs,
            "gold": int(gold),
            "score": float(proba_val),
            "score_prompt_tail": prompt_tail_score,
            "score_source": score_source,
            "rounds_used": rounds_used,
            "n_tool_calls": len(tool_calls_log),
            "tool_calls": tool_calls_log,
            "thinking": thinking_txt[:2000],
            "final_response": last_text[:1500],
            "raw_response_with_special": last_text_with_special[:4000],
            "status": status_tag,
        }

    def score_split(split_name, full_rows, lo, hi):
        if hi <= lo:
            return
        for start in range(lo, hi, args.chunk_size):
            end = min(start + args.chunk_size, hi)
            cp = (
                pred_dir
                / f"{task}_{split_name}_{mode_tag}_{start:06d}_{end - 1:06d}.json"
            )
            if cp.exists():
                print(f"  skip existing {cp.name}", flush=True)
                continue
            print(f"  start chunk {cp.name}", flush=True)
            out = []
            for i in range(start, end):
                rec = run_one_sample(full_rows[i], i)
                out.append(rec)
                if (i - start + 1) % 20 == 0:
                    print(f"    [{split_name}] {i - start + 1}/{end - start} "
                          f"rounds_avg="
                          f"{np.mean([x['rounds_used'] for x in out]):.2f} "
                          f"tool_calls_avg="
                          f"{np.mean([x['n_tool_calls'] for x in out]):.2f}",
                          flush=True)
            cp.write_text(json.dumps(out, ensure_ascii=False))
            print(f"  wrote {cp.name} ({len(out)} samples)", flush=True)

    score_split("val", val, val_a, val_b)
    score_split("test", test, test_a, test_b)

    # try aggregation if full coverage
    def coverage(split_name, full_len):
        cov = np.zeros(full_len, dtype=bool)
        for cp in pred_dir.glob(f"{task}_{split_name}_{mode_tag}_*.json"):
            m = re.search(r"_(\d{6})_(\d{6})\.json$", cp.name)
            if m:
                lo_, hi_ = int(m.group(1)), int(m.group(2))
                cov[lo_: hi_ + 1] = True
        return bool(cov.all()), int(cov.sum()), int(full_len)

    val_full, vc, vt = coverage("val", len(val))
    test_full, tc, tt = coverage("test", len(test))
    print(f"After this job: val coverage = {vc}/{vt}  "
          f"test coverage = {tc}/{tt}", flush=True)
    if not (val_full and test_full):
        print("Not all chunks present yet; skipping aggregation.", flush=True)
        return

    val_items, test_items = [], []
    for cp in sorted(pred_dir.glob(f"{task}_val_{mode_tag}_*.json")):
        val_items.extend(json.loads(cp.read_text()))
    for cp in sorted(pred_dir.glob(f"{task}_test_{mode_tag}_*.json")):
        test_items.extend(json.loads(cp.read_text()))
    val_items.sort(key=lambda x: x["index"])
    test_items.sort(key=lambda x: x["index"])
    yv = np.array([x["gold"] for x in val_items])
    yt = np.array([x["gold"] for x in test_items])
    sv = np.array([x["score"] for x in val_items])
    st = np.array([x["score"] for x in test_items])
    thr = select_threshold(yv, sv)
    auc, ap, f1v = metrics(yt, st, thr)
    sv_pt = np.array([x["score_prompt_tail"] for x in val_items])
    st_pt = np.array([x["score_prompt_tail"] for x in test_items])
    thr_pt = select_threshold(yv, sv_pt)
    auc_pt, ap_pt, f1_pt = metrics(yt, st_pt, thr_pt)

    rows_out = [
        ["task", "arm", "auroc", "auprc", "f1", "thr"],
        [task, "clmbrcosine_gemma4_thinking_proba_short_pubmed",
         auc, ap, f1v, thr],
        [task, "clmbrcosine_gemma4_thinking_proba_short_pubmed_prompt_tail",
         auc_pt, ap_pt, f1_pt, thr_pt],
    ]
    resdir = args.run_root / "results"
    resdir.mkdir(parents=True, exist_ok=True)
    csv_path = resdir / "comparison_clmbrcosine_gemma4_thinking_proba_short_pubmed.csv"
    with csv_path.open("w", newline="") as f:
        w = csv.writer(f)
        for row in rows_out:
            w.writerow(row)
    print(f"Aggregation done. Wrote {csv_path}", flush=True)


if __name__ == "__main__":
    main()
