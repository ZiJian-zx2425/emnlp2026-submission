#!/usr/bin/env python3
from __future__ import annotations

import argparse
import glob
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


CAER_MOD = Path(__file__).with_name("build_caer_retrieval_evidence.py")
VARIANTS = {
    "anchor70_story30": (0.70, 0.30),
    "anchor50_story50": (0.50, 0.50),
    "story_only": (0.00, 1.00),
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--task", default="Readmission30d")
    p.add_argument("--expanded-l0-jsonl", type=Path, required=True)
    p.add_argument("--query-trace-dir", type=Path, required=True)
    p.add_argument("--candidate-trace-dir", type=Path, required=True)
    p.add_argument("--train-roots", type=Path, nargs="+", required=True)
    p.add_argument("--source-names", nargs="+", required=True)
    p.add_argument("--out-root", type=Path, required=True)
    p.add_argument("--raw-jsonl", type=Path, required=True)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--shard-index", type=int, default=0)
    p.add_argument("--candidate-k", type=int, default=10)
    p.add_argument("--top-k", type=int, default=5)
    p.add_argument("--pilot-n", type=int, default=100)
    p.add_argument("--model", default="gpt-5.5")
    p.add_argument("--codex-bin", default=None)
    p.add_argument("--timeout", type=int, default=300)
    p.add_argument("--delay", type=float, default=0.5)
    p.add_argument("--max-doc-chars-query", type=int, default=1600)
    p.add_argument("--max-doc-chars-candidate", type=int, default=900)
    return p.parse_args()


def load_caer_mod():
    spec = importlib.util.spec_from_file_location("caer_mod", str(CAER_MOD))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def read_jsonl_many(pattern: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in sorted(glob.glob(pattern)):
        rows.extend(read_jsonl(Path(path)))
    return rows


def load_train_docs(paths: list[Path], source_names: list[str], task: str, needed: dict[str, set[int]]) -> dict[tuple[str, int], str]:
    out: dict[tuple[str, int], str] = {}
    for src, root in zip(source_names, paths):
        want = needed.get(src, set())
        if not want:
            continue
        filtered_idx = -1
        with (root / task / "dataset_train.jsonl").open() as f:
            for line in f:
                if '"history_clmbr_embedding"' not in line:
                    continue
                filtered_idx += 1
                if filtered_idx not in want:
                    continue
                r = json.loads(line)
                out[(src, filtered_idx)] = r.get("history_document", "")
                if sum(1 for k in out if k[0] == src) >= len(want):
                    break
    return out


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
        "/path/to/project",
        "-m",
        model,
        "-",
    ]
    try:
        r = subprocess.run(cmd, input=prompt, text=True, capture_output=True, timeout=timeout)
        return extract_response(r.stdout), r.stderr, int(r.returncode)
    except subprocess.TimeoutExpired:
        return "", "TIMEOUT", 124


def brief_events(events: list[dict[str, Any]], n: int) -> str:
    lines = []
    for ev in events[:n]:
        display = str(ev.get("display") or ev.get("code") or ev.get("token") or "unknown")
        rel = str(ev.get("relative_time_text") or "time unavailable")
        val = float(ev.get("trace_contribution", ev.get("contribution", 0.0)))
        lines.append(f"- {display}; {rel}; contribution {val:+.4f}")
    return "\n".join(lines) if lines else "- none"


def clip_doc(doc: str, n: int) -> str:
    doc = re.sub(r"\s+", " ", doc or "").strip()
    if len(doc) <= n:
        return doc
    return doc[:n].rsplit(" ", 1)[0] + " ..."


def parse_scores(text: str, candidate_k: int) -> dict[int, dict[str, Any]]:
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if not m:
        return {}
    try:
        obj = json.loads(m.group(0))
    except Exception:
        return {}
    vals = obj.get("candidates") or obj.get("scores") or []
    out: dict[int, dict[str, Any]] = {}
    if not isinstance(vals, list):
        return out
    for rec in vals:
        if not isinstance(rec, dict):
            continue
        cid = str(rec.get("candidate_id") or rec.get("id") or "").upper().replace("C", "")
        if not cid.isdigit():
            continue
        idx = int(cid)
        if not 1 <= idx <= candidate_k:
            continue
        cleaned: dict[str, Any] = {"candidate_id": f"C{idx:02d}"}
        for key in [
            "positive_story_support",
            "negative_story_support",
            "history_needed",
            "history_relevance",
            "doc_alignment",
            "contradiction",
            "final_evidence_usefulness",
        ]:
            try:
                cleaned[key] = max(0.0, min(2.0, float(rec.get(key, 0.0))))
            except (TypeError, ValueError):
                cleaned[key] = 0.0
        cleaned["rationale"] = str(rec.get("rationale", ""))[:500]
        out[idx] = cleaned
    return out


def story_score(score: dict[str, Any]) -> float:
    pos = float(score.get("positive_story_support", 0.0))
    neg = float(score.get("negative_story_support", 0.0))
    hist = float(score.get("history_relevance", 0.0))
    doc = float(score.get("doc_alignment", 0.0))
    useful = float(score.get("final_evidence_usefulness", 0.0))
    contra = float(score.get("contradiction", 0.0))
    raw = 0.18 * pos + 0.14 * neg + 0.18 * hist + 0.22 * doc + 0.28 * useful - 0.25 * contra
    return max(0.0, min(1.0, raw / 2.0))


def build_prompt(query_doc: str, query_trace: dict[str, Any], candidates: list[dict[str, Any]]) -> str:
    blocks = []
    for i, c in enumerate(candidates, start=1):
        tr = c["trace"]
        ev = c["evidence"]
        blocks.append(
            f"Candidate C{i:02d}\n"
            f"Original L0 rank: {int(ev['rank'])}\n"
            f"Absolute CLMBR+LR risk difference from query: {float(ev['abs_delta_lr']):.8f}\n"
            "Current-admission document:\n"
            f"{c['doc']}\n\n"
            "Candidate risk-increasing attributors:\n"
            f"{brief_events(tr.get('top_pos_events', []), 4)}\n"
            "Candidate risk-decreasing/protective attributors:\n"
            f"{brief_events(tr.get('top_neg_events', []), 4)}\n"
            "Candidate most recent influential attributors:\n"
            f"{brief_events(tr.get('most_recent_top_events', []), 4)}\n"
            "Precomputed attribution overlap with query:\n"
            f"- signed overlap: {float(ev.get('signed_trace_overlap', 0.0)):.4f}\n"
            f"- recent overlap: {float(ev.get('recent_trace_overlap', 0.0)):.4f}\n"
            f"- opposing overlap: {float(ev.get('opposing_trace_overlap', 0.0)):.4f}\n"
        )
    return (
        "You are judging evidence candidates for 30-day readmission retrieval.\n"
        "The candidates are already top10 CLMBR+LR logit-nearest patients. Your job is NOT to predict the outcome and NOT to freely leave this neighborhood. "
        "Your job is to judge whether each candidate provides a coherent clinical storyline for comparing with the query.\n\n"
        "Time window definition:\n"
        "- The current document starts at admission time.\n"
        "- For this readmission task, the current document ends at discharge/prediction time.\n"
        "- Attributors may refer to current-admission or pre-admission history. Historical attributors are useful only if they form a clinically coherent continuation with the current document; otherwise treat them as noise.\n\n"
        "Interpretation of attributors:\n"
        "- Risk-increasing attributors are CLMBR+LR reasons pushing readmission risk upward.\n"
        "- Risk-decreasing/protective attributors are CLMBR+LR reasons pulling readmission risk downward.\n"
        "- The current document is more detailed about this admission. The attributors provide direction for what history/current factors are worth reasoning about.\n\n"
        "For each candidate, score 0, 1, or 2 for:\n"
        "- positive_story_support: risk-increasing attributors and document form a coherent high-risk story.\n"
        "- negative_story_support: risk-decreasing attributors and document form a coherent lower-risk/protective story.\n"
        "- history_needed: history is needed to understand the candidate beyond the current document.\n"
        "- history_relevance: historical attributors are clinically connected to the current document rather than noise.\n"
        "- doc_alignment: current document supports the attributor-directed story.\n"
        "- contradiction: current document contradicts or undermines the attributor-directed story.\n"
        "- final_evidence_usefulness: overall usefulness as evidence for comparing with the query among these similar patients.\n\n"
        "Query current-admission document:\n"
        f"{query_doc}\n\n"
        "Query risk-increasing attributors:\n"
        f"{brief_events(query_trace.get('top_pos_events', []), 5)}\n"
        "Query risk-decreasing/protective attributors:\n"
        f"{brief_events(query_trace.get('top_neg_events', []), 5)}\n"
        "Query most recent influential attributors:\n"
        f"{brief_events(query_trace.get('most_recent_top_events', []), 5)}\n\n"
        "Candidates:\n\n"
        + "\n---\n".join(blocks)
        + "\n\nReturn ONLY valid JSON with this schema:\n"
        '{"candidates":[{"candidate_id":"C01","positive_story_support":0,"negative_story_support":0,"history_needed":0,"history_relevance":0,"doc_alignment":0,"contradiction":0,"final_evidence_usefulness":0,"rationale":"short"}]}\n'
        "Include all candidates C01 through C10. Do not include outcome labels or readmission probability.\n"
    )


def balanced_pilot(rows: list[dict[str, Any]], n: int) -> list[dict[str, Any]]:
    pos = [r for r in rows if int(r["query_meta"]["gold"]) == 1]
    neg = [r for r in rows if int(r["query_meta"]["gold"]) == 0]
    half = min(n // 2, len(pos), len(neg))
    chosen = pos[:half] + neg[: n - half]
    return sorted(chosen, key=lambda r: int(r["query_meta"]["query_index"]))


def main() -> None:
    args = parse_args()
    if len(args.train_roots) != len(args.source_names):
        raise SystemExit("--train-roots and --source-names must have same length")
    caer = load_caer_mod()
    codex_bin = args.codex_bin or find_codex_bin()

    all_rows = sorted(read_jsonl(args.expanded_l0_jsonl), key=lambda r: int(r["query_meta"]["query_index"]))
    rows = balanced_pilot(all_rows, args.pilot_n)
    shard_rows = rows[args.shard_index * len(rows) // args.num_shards:(args.shard_index + 1) * len(rows) // args.num_shards]

    q_rows = read_jsonl_many(str(args.query_trace_dir / "readmission_trace_query.*.jsonl"))
    c_rows = read_jsonl_many(str(args.candidate_trace_dir / "expanded_readmission_candidate_trace.*.jsonl"))
    q_by_key = {(int(r["patient_id"]), int(r["encounter_id"])): r for r in q_rows}
    c_by_train = {int(r["train_index"]): r for r in c_rows}
    need_q = {(int(r["query_meta"]["patient_id"]), int(r["query_meta"]["encounter_id"])) for r in shard_rows}
    need_local: dict[str, set[int]] = {}
    for r in shard_rows:
        for ev in (r.get("selected_evidence") or [])[: args.candidate_k]:
            need_local.setdefault(str(ev["source"]), set()).add(int(ev["local_train_index"]))
    test_docs = caer.load_test_docs(args.root / args.task / "dataset_test.jsonl", need_q)
    train_docs = load_train_docs(args.train_roots, args.source_names, args.task, need_local)

    args.out_root.mkdir(parents=True, exist_ok=True)
    args.raw_jsonl.parent.mkdir(parents=True, exist_ok=True)
    variant_files = {
        name: (args.out_root / name / f"top5_trace_evidence.shard_{args.shard_index}of{args.num_shards}.jsonl")
        for name in VARIANTS
    }
    for p in variant_files.values():
        p.parent.mkdir(parents=True, exist_ok=True)

    done: set[int] = set()
    if args.raw_jsonl.exists():
        for line in args.raw_jsonl.read_text().splitlines():
            if line.strip():
                done.add(int(json.loads(line)["query_index"]))

    with args.raw_jsonl.open("a") as rawout:
        outs = {name: path.open("a") for name, path in variant_files.items()}
        try:
            for r in shard_rows:
                qm = r["query_meta"]
                qidx = int(qm["query_index"])
                if qidx in done:
                    continue
                qkey = (int(qm["patient_id"]), int(qm["encounter_id"]))
                q_trace = q_by_key.get(qkey)
                if q_trace is None:
                    continue
                candidate_objs = []
                for ev in (r.get("selected_evidence") or [])[: args.candidate_k]:
                    train_index = int(ev["train_index"])
                    c_trace = c_by_train.get(train_index)
                    if c_trace is None:
                        continue
                    candidate_objs.append({
                        "evidence": ev,
                        "trace": c_trace,
                        "doc": clip_doc(train_docs.get((str(ev["source"]), int(ev["local_train_index"])), ""), args.max_doc_chars_candidate),
                    })
                if len(candidate_objs) < args.top_k:
                    continue
                prompt = build_prompt(
                    clip_doc(test_docs.get(qkey, ""), args.max_doc_chars_query),
                    q_trace,
                    candidate_objs,
                )
                text, stderr, rc = call_codex(codex_bin, prompt, args.model, args.timeout)
                scores = parse_scores(text, len(candidate_objs))
                if len(scores) < len(candidate_objs):
                    for i in range(1, len(candidate_objs) + 1):
                        scores.setdefault(i, {
                            "candidate_id": f"C{i:02d}",
                            "positive_story_support": 0.0,
                            "negative_story_support": 0.0,
                            "history_needed": 0.0,
                            "history_relevance": 0.0,
                            "doc_alignment": 0.0,
                            "contradiction": 0.0,
                            "final_evidence_usefulness": 0.0,
                            "rationale": "missing_or_parse_fallback",
                        })
                rawout.write(json.dumps({
                    "query_index": qidx,
                    "returncode": rc,
                    "scores": [scores[i] for i in range(1, len(candidate_objs) + 1)],
                    "response": text,
                    "stderr_tail": stderr[-1000:],
                }) + "\n")
                rawout.flush()

                for variant, (anchor_w, story_w) in VARIANTS.items():
                    ranked = []
                    for i, obj in enumerate(candidate_objs, start=1):
                        anchor = (len(candidate_objs) + 1 - i) / len(candidate_objs)
                        st = story_score(scores[i])
                        final = anchor_w * anchor + story_w * st
                        ranked.append((final, -i, i, st))
                    ranked.sort(reverse=True)
                    selected = []
                    for final, _neg_i, i, st in ranked[: args.top_k]:
                        ev = dict(candidate_objs[i - 1]["evidence"])
                        ev["score"] = float(final)
                        ev["storyline_score"] = float(st)
                        ev["anchor_score"] = float((len(candidate_objs) + 1 - i) / len(candidate_objs))
                        ev["storyline_judge"] = scores[i]
                        ev["evidence_role"] = f"storyline_judge_{variant}"
                        selected.append(ev)
                    out = {
                        "query_meta": {
                            "query_index": qidx,
                            "patient_id": int(qm["patient_id"]),
                            "encounter_id": int(qm["encounter_id"]),
                            "gold": int(qm["gold"]),
                        },
                        "task": args.task,
                        "method": f"expanded_0_59_storyline_judge_{variant}",
                        "q_lr_prob": float(r["q_lr_prob"]),
                        "candidate_limit": args.candidate_k,
                        "selected_train_idx": [int(x["train_index"]) for x in selected],
                        "selected_lr_probs": [float(x["candidate_lr_prob"]) for x in selected],
                        "selected_known_outcomes": [int(x["known_outcome"]) for x in selected],
                        "selected_evidence": selected,
                        "all_candidate_scores": list(r.get("selected_evidence") or [])[: args.candidate_k],
                        "query_trace_summary": {},
                    }
                    outs[variant].write(json.dumps(out) + "\n")
                    outs[variant].flush()
                print(f"[storyline] query={qidx} parsed={len(scores)} rc={rc}", flush=True)
                if args.delay > 0:
                    time.sleep(args.delay)
        finally:
            for f in outs.values():
                f.close()


if __name__ == "__main__":
    main()
