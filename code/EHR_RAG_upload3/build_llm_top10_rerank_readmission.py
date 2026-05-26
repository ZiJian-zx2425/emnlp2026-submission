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
MODES = ["attr_only", "doc_only", "attr_doc_interaction"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--task", default="Readmission30d")
    p.add_argument("--expanded-l0-jsonl", type=Path, required=True)
    p.add_argument("--query-trace-dir", type=Path, required=True)
    p.add_argument("--candidate-trace-dir", type=Path, required=True)
    p.add_argument("--train-roots", type=Path, nargs="+", required=True)
    p.add_argument("--source-names", nargs="+", required=True)
    p.add_argument("--mode", required=True, choices=MODES)
    p.add_argument("--out-jsonl", type=Path, required=True)
    p.add_argument("--raw-jsonl", type=Path, required=True)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--shard-index", type=int, default=0)
    p.add_argument("--candidate-k", type=int, default=10)
    p.add_argument("--top-k", type=int, default=5)
    p.add_argument("--model", default="gpt-5.5")
    p.add_argument("--codex-bin", default=None)
    p.add_argument("--timeout", type=int, default=240)
    p.add_argument("--delay", type=float, default=0.5)
    p.add_argument("--max-doc-chars-query", type=int, default=1400)
    p.add_argument("--max-doc-chars-candidate", type=int, default=850)
    return p.parse_args()


def load_caer_mod():
    spec = importlib.util.spec_from_file_location("caer_mod", str(CAER_MOD))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open() as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def read_jsonl_many(pattern: str) -> list[dict[str, Any]]:
    rows = []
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
    matches = sorted(
        glob.glob("<LOCAL_HOME>/.vscode-server/extensions/openai.chatgpt-*/bin/linux-x86_64/codex")
    )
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


def parse_selected(text: str, top_k: int, candidate_k: int) -> list[int] | None:
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if m:
        try:
            obj = json.loads(m.group(0))
            vals = obj.get("selected_candidate_ids") or obj.get("selected_ids") or obj.get("selected")
            if isinstance(vals, list):
                out = []
                for v in vals:
                    s = str(v).strip().upper().replace("C", "")
                    if s.isdigit():
                        out.append(int(s))
                out = [x for x in out if 1 <= x <= candidate_k]
                if len(out) >= top_k:
                    return out[:top_k]
        except Exception:
            pass
    m = re.search(r"\[([0-9C,\s]+)\]", text, re.I)
    if m:
        out = []
        for part in m.group(1).split(","):
            s = part.strip().upper().replace("C", "")
            if s.isdigit():
                out.append(int(s))
        out = [x for x in out if 1 <= x <= candidate_k]
        if len(out) >= top_k:
            return out[:top_k]
    return None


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


def build_prompt(
    *,
    mode: str,
    query_doc: str,
    query_trace: dict[str, Any],
    candidates: list[dict[str, Any]],
    top_k: int,
    candidate_k: int,
) -> str:
    mode_instruction = {
        "attr_only": (
            "Use ONLY the CLMBR+LR attributor profiles and L0 rank/risk distance. "
            "Ignore patient document text except for identifiers. Select the five candidates whose attributor mechanisms best match the query while respecting L0 rank."
        ),
        "doc_only": (
            "Use ONLY the patient documents and L0 rank/risk distance. Ignore attributor lists and overlap scores. "
            "Select the five candidates whose current-admission clinical trajectory is most similar and readmission-relevant."
        ),
        "attr_doc_interaction": (
            "Use BOTH information sources and explicitly judge their interaction. "
            "The attributor is the basis of the CLMBR+LR logit: it summarizes how all history plus current information produced the risk score. "
            "The document is the detailed current admission description and is more directly tied to the next readmission outcome. "
            "Promote candidates when the document supports the same clinical mechanism indicated by the attributor. Penalize text-only matches not supported by attributors, attribution-only matches with incompatible current admission context, and opposing mechanisms."
        ),
    }[mode]
    blocks = []
    for i, c in enumerate(candidates, start=1):
        trace = c["trace"]
        ev = c["evidence"]
        doc_text = "" if mode == "attr_only" else f"\nDocument:\n{c['doc']}\n"
        attr_text = "" if mode == "doc_only" else (
            "\nAttributor profile:\n"
            "Risk-increasing factors:\n"
            f"{brief_events(trace.get('top_pos_events', []), 5)}\n"
            "Risk-decreasing/protective factors:\n"
            f"{brief_events(trace.get('top_neg_events', []), 5)}\n"
            "Most recent influential factors:\n"
            f"{brief_events(trace.get('most_recent_top_events', []), 5)}\n"
            "Precomputed overlaps vs query:\n"
            f"- signed attribution overlap: {float(ev.get('signed_trace_overlap', 0.0)):.4f}\n"
            f"- recent attribution overlap: {float(ev.get('recent_trace_overlap', 0.0)):.4f}\n"
            f"- opposing attribution overlap: {float(ev.get('opposing_trace_overlap', 0.0)):.4f}\n"
        )
        blocks.append(
            f"Candidate C{i:02d}\n"
            f"Original L0 rank: {int(ev['rank'])}\n"
            f"Absolute risk difference from query: {float(ev['abs_delta_lr']):.8f}\n"
            f"{doc_text}"
            f"{attr_text}"
        )
    query_doc_text = "" if mode == "attr_only" else f"Query current-admission document:\n{query_doc}\n\n"
    query_attr_text = "" if mode == "doc_only" else (
        "Query CLMBR+LR attributor profile:\n"
        "Risk-increasing factors:\n"
        f"{brief_events(query_trace.get('top_pos_events', []), 8)}\n"
        "Risk-decreasing/protective factors:\n"
        f"{brief_events(query_trace.get('top_neg_events', []), 8)}\n"
        "Most recent influential factors:\n"
        f"{brief_events(query_trace.get('most_recent_top_events', []), 8)}\n\n"
    )
    return (
        "You are reranking similar patients for 30-day readmission evidence retrieval.\n"
        f"Task: choose exactly {top_k} candidates from C01-C{candidate_k:02d}.\n"
        "The candidates are already the CLMBR+LR local top10 by logit/risk similarity. Do not ignore L0 rank. "
        "Only promote a lower-ranked candidate when the requested evidence clearly supports stronger similarity.\n"
        "Never use outcome labels; no outcome labels are provided.\n\n"
        f"Rerank mode:\n{mode_instruction}\n\n"
        f"{query_doc_text}"
        f"{query_attr_text}"
        "Candidates:\n\n"
        + "\n---\n".join(blocks)
        + "\n\nReturn ONLY valid JSON with this schema:\n"
        '{"selected_candidate_ids":["C01","C02","C03","C04","C05"],"brief_reason":"one sentence"}\n'
    )


def main() -> None:
    args = parse_args()
    if len(args.train_roots) != len(args.source_names):
        raise SystemExit("--train-roots and --source-names must have same length")
    caer = load_caer_mod()
    codex_bin = args.codex_bin or find_codex_bin()
    rows = sorted(read_jsonl(args.expanded_l0_jsonl), key=lambda r: int(r["query_meta"]["query_index"]))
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

    args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    args.raw_jsonl.parent.mkdir(parents=True, exist_ok=True)
    done: set[int] = set()
    if args.out_jsonl.exists():
        with args.out_jsonl.open() as f:
            for line in f:
                if line.strip():
                    done.add(int(json.loads(line)["query_meta"]["query_index"]))

    with args.out_jsonl.open("a") as fout, args.raw_jsonl.open("a") as rawout:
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
                mode=args.mode,
                query_doc=clip_doc(test_docs.get(qkey, ""), args.max_doc_chars_query),
                query_trace=q_trace,
                candidates=candidate_objs,
                top_k=args.top_k,
                candidate_k=len(candidate_objs),
            )
            text, stderr, rc = call_codex(codex_bin, prompt, args.model, args.timeout)
            selected_nums = parse_selected(text, args.top_k, len(candidate_objs))
            if selected_nums is None:
                selected_nums = list(range(1, args.top_k + 1))
            selected = []
            for num in selected_nums[: args.top_k]:
                ev = dict(candidate_objs[num - 1]["evidence"])
                ev["score"] = float(args.candidate_k + 1 - num)
                ev["evidence_role"] = f"llm_{args.mode}"
                selected.append(ev)
            out = {
                "query_meta": {
                    "query_index": qidx,
                    "patient_id": int(qm["patient_id"]),
                    "encounter_id": int(qm["encounter_id"]),
                    "gold": int(qm["gold"]),
                },
                "task": args.task,
                "method": f"expanded_0_59_llm_{args.mode}_top10",
                "q_lr_prob": float(r["q_lr_prob"]),
                "candidate_limit": args.candidate_k,
                "selected_train_idx": [int(x["train_index"]) for x in selected],
                "selected_lr_probs": [float(x["candidate_lr_prob"]) for x in selected],
                "selected_known_outcomes": [int(x["known_outcome"]) for x in selected],
                "selected_evidence": selected,
                "all_candidate_scores": list(r.get("selected_evidence") or [])[: args.candidate_k],
                "query_trace_summary": {},
            }
            rawout.write(json.dumps({
                "query_index": qidx,
                "mode": args.mode,
                "returncode": rc,
                "selected": selected_nums,
                "response": text,
                "stderr_tail": stderr[-1000:],
            }) + "\n")
            rawout.flush()
            fout.write(json.dumps(out) + "\n")
            fout.flush()
            print(f"[{args.mode}] query={qidx} selected={selected_nums} rc={rc}", flush=True)
            if args.delay > 0:
                time.sleep(args.delay)


if __name__ == "__main__":
    main()
