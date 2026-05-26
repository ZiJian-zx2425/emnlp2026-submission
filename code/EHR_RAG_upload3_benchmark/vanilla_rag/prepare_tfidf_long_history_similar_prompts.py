#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import gzip
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize as sparse_normalize


ROOT = Path("/path/to/project")
DATA_ROOT = ROOT / "results_all/s1_ehrshot_admissionv4"
NOTES_PATH = Path(
    "/path/to/restricted_data/MIMICIVnotes/physionet.org/files/mimic-iv-note/2.2/note/discharge.csv.gz"
)
BATCHES = ["batch_0_19", "batch_20_29", "batch_30_39", "batch_40_49", "batch_50_59"]

TASKS = {
    "readmission30": {
        "task": "Readmission30d",
        "case_index": ROOT / "final_result/admissionv4_readmission_test2000_docs/case_index.jsonl",
        "out_dir": ROOT / "final_result/benchmark/vanilla_text_rag_tfidf_top5/readmission30_test2000",
        "task_name": "30-day readmission",
        "positive": "readmission within 30 days after discharge",
        "negative": "no readmission within 30 days after discharge",
        "question": "Will this patient be readmitted within 30 days after discharge?",
        "similar_outcome": "30-day readmission outcome",
    },
    "mortality30": {
        "task": "MortalityNextAdmission",
        "case_index": ROOT / "final_result/admissionv4_mortality30_test2000_docs/case_index.jsonl",
        "out_dir": ROOT / "final_result/benchmark/vanilla_text_rag_tfidf_top5/mortality30_test2000",
        "task_name": "30-day post-discharge mortality",
        "positive": "death within 30 days after discharge",
        "negative": "survival beyond 30 days after discharge",
        "question": "Will this patient die within 30 days after discharge?",
        "similar_outcome": "30-day post-discharge mortality outcome",
    },
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--task-key", choices=sorted(TASKS), required=True)
    p.add_argument("--data-root", type=Path, default=DATA_ROOT)
    p.add_argument("--notes-path", type=Path, default=NOTES_PATH)
    p.add_argument("--case-index", type=Path, default=None)
    p.add_argument("--out-dir", type=Path, default=None)
    p.add_argument("--top-k", type=int, default=5)
    p.add_argument("--max-features", type=int, default=200000)
    p.add_argument("--min-df", type=int, default=2)
    p.add_argument("--query-batch-size", type=int, default=128)
    p.add_argument("--max-current-note-chars", type=int, default=0)
    p.add_argument("--max-similar-note-chars", type=int, default=12000)
    p.add_argument("--max-history-chars", type=int, default=0)
    p.add_argument("--max-similar-history-chars", type=int, default=12000)
    return p.parse_args()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def clip(text: str | None, max_chars: int) -> str:
    s = str(text or "")
    if max_chars and len(s) > max_chars:
        return s[:max_chars].rstrip() + "\n[truncated]"
    return s


def clean_for_tfidf(text: str) -> str:
    # Keep the code-description language, but normalize whitespace and obvious markup.
    text = re.sub(r"```.*?```", " ", text, flags=re.DOTALL)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def fenced_block(text: str, start_heading: str, end_heading: str | None = None) -> str:
    start = text.find(start_heading)
    if start < 0:
        return ""
    block_start = text.find("```text", start)
    if block_start < 0:
        return ""
    block_start = text.find("\n", block_start)
    if block_start < 0:
        return ""
    block_start += 1
    search_until = len(text)
    if end_heading:
        end_limit = text.find(end_heading, block_start)
        if end_limit >= 0:
            search_until = end_limit
    block_end = text.find("```", block_start, search_until)
    if block_end < 0:
        return ""
    return text[block_start:block_end].strip()


def extract_current_history_and_note(case_md_path: Path) -> tuple[str, str]:
    text = case_md_path.read_text(encoding="utf-8")
    return (
        fenced_block(text, "## History Document", "## Clinical Note"),
        fenced_block(text, "## Clinical Note", "# Similar Patients"),
    )


def load_train_rows(data_root: Path, task: str, max_prompt_history_chars: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    skipped = 0
    for batch in BATCHES:
        path = data_root / batch / task / "dataset_train.jsonl"
        with path.open(encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                md = row.setdefault("metadata", {})
                md.setdefault("admissionv4_batch", batch)
                hist = row.get("history_document") or ""
                if not hist.strip():
                    skipped += 1
                    continue
                md = row.get("metadata") or {}
                rows.append(
                    {
                        "metadata": {
                            "patient_id": md["patient_id"],
                            "encounter_id": md["encounter_id"],
                            "admissionv4_batch": md.get("admissionv4_batch", batch),
                        },
                        "labels": {task: label(row, task)},
                        "history_document": clip(hist, max_prompt_history_chars),
                        "tfidf_text": clean_for_tfidf(hist),
                    }
                )
    if skipped:
        print(f"[warn] skipped {skipped} train rows without history_document", flush=True)
    return rows


def load_notes(notes_path: Path, needed_hadm: set[int], max_chars: int) -> dict[int, str]:
    notes: dict[int, str] = {}
    with gzip.open(notes_path, "rt", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                hadm = int(row.get("hadm_id") or "")
            except ValueError:
                continue
            if hadm not in needed_hadm:
                continue
            notes[hadm] = clip(row.get("text") or "", max_chars)
            if len(notes) >= len(needed_hadm):
                break
    return notes


def label(row: dict[str, Any], task: str) -> int:
    return int((row.get("labels") or {}).get(task, 0))


def meta(row: dict[str, Any]) -> dict[str, Any]:
    return row.get("metadata") or {}


def hadm_id(row: dict[str, Any]) -> int:
    return int(meta(row)["encounter_id"])


def patient_id(row: dict[str, Any]) -> int:
    return int(meta(row)["patient_id"])


def build_prompt(task_meta: dict[str, Any], case: dict[str, Any], similar_rows: list[dict[str, Any]]) -> str:
    parts = [
        "[TASK]",
        f"Clinical prediction task: {task_meta['task_name']}.",
        task_meta["question"],
        "Label definition:",
        f"- 0 = {task_meta['negative']}",
        f"- 1 = {task_meta['positive']}",
        "",
        "[CURRENT PATIENT HISTORY DOCUMENT]",
        case["history_document"],
        "",
        "[CURRENT PATIENT DISCHARGE SUMMARY]",
        case["clinical_note"],
        "",
        "[RETRIEVED PATIENTS FROM TEXT RAG]",
    ]
    for nb in similar_rows:
        parts.extend(
            [
                "",
                (
                    f"Retrieved Patient {nb['rank']} "
                    f"({task_meta['similar_outcome']}: {nb['true_outcome']})"
                ),
                "History Document:",
                nb["history_document"],
                "Discharge Summary:",
                nb["clinical_note"],
            ]
        )
    parts.extend(
        [
            "",
            (
                "Based on the current patient and the retrieved patients above, estimate the "
                "probability of label 1. Also provide a binary decision and your certainty.\n\n"
                "Output ONLY a JSON:\n"
                '{"p_gpt": <0.00 to 1.00>, "decision": <0 or 1>, "certainty": <0.00 to 1.00>}'
            ),
        ]
    )
    return "\n\n".join(parts)


def main() -> None:
    args = parse_args()
    task_meta = dict(TASKS[args.task_key])
    task = task_meta["task"]
    case_index = args.case_index or task_meta["case_index"]
    out_dir = args.out_dir or task_meta["out_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[setup] task={task} case_index={case_index} out_dir={out_dir}", flush=True)
    cases = read_jsonl(case_index)
    print(f"[1/6] loading {len(cases)} current cases", flush=True)
    current_histories: list[str] = []
    current_notes: list[str] = []
    for rec in cases:
        hist, note = extract_current_history_and_note(Path(rec["document_path"]))
        current_histories.append(clip(hist, args.max_history_chars))
        current_notes.append(clip(note, args.max_current_note_chars))

    print("[2/6] loading train long history documents", flush=True)
    train_rows = load_train_rows(args.data_root, task, args.max_similar_history_chars)
    train_texts = [str(r.get("tfidf_text") or "") for r in train_rows]
    current_texts = [clean_for_tfidf(x) for x in current_histories]

    print("[3/6] fitting TF-IDF and retrieving top5 train patients", flush=True)
    vectorizer = TfidfVectorizer(
        lowercase=True,
        stop_words="english",
        ngram_range=(1, 2),
        min_df=args.min_df,
        max_features=args.max_features,
        sublinear_tf=True,
    )
    train_mat = sparse_normalize(vectorizer.fit_transform(train_texts), norm="l2", copy=False)
    query_mat = sparse_normalize(vectorizer.transform(current_texts), norm="l2", copy=False)

    retrieval: list[list[tuple[int, float]]] = []
    needed_train_hadm: set[int] = set()
    for start in range(0, query_mat.shape[0], args.query_batch_size):
        end = min(start + args.query_batch_size, query_mat.shape[0])
        scores_mat = query_mat[start:end] @ train_mat.T
        for local_i in range(scores_mat.shape[0]):
            row = scores_mat.getrow(local_i)
            if row.nnz == 0:
                top_idx = np.arange(min(args.top_k, len(train_rows)), dtype=np.int64)
                top_scores = np.zeros(len(top_idx), dtype=np.float32)
            else:
                data = row.data
                indices = row.indices
                n = min(args.top_k, len(data))
                part = np.argpartition(-data, n - 1)[:n]
                order = part[np.argsort(-data[part])]
                top_idx = indices[order]
                top_scores = data[order]
            cur: list[tuple[int, float]] = []
            for ti, score in zip(top_idx.tolist(), top_scores.tolist()):
                needed_train_hadm.add(hadm_id(train_rows[int(ti)]))
                cur.append((int(ti), float(score)))
            retrieval.append(cur)
        print(f"  retrieved {end}/{query_mat.shape[0]} queries", flush=True)

    print(f"[4/6] loading discharge notes for {len(needed_train_hadm)} train neighbors", flush=True)
    train_notes = load_notes(args.notes_path, needed_train_hadm, args.max_similar_note_chars)

    print("[5/6] writing prompts and retrieval index", flush=True)
    prompt_path = out_dir / "prompts_variant_a.jsonl"
    retrieval_path = out_dir / "retrieval_top5.jsonl"
    with prompt_path.open("w", encoding="utf-8") as pf, retrieval_path.open("w", encoding="utf-8") as rf:
        for case, hist, note, neighbors in zip(cases, current_histories, current_notes, retrieval):
            sim_rows: list[dict[str, Any]] = []
            retrieval_records: list[dict[str, Any]] = []
            for rank, (ti, score) in enumerate(neighbors, start=1):
                tr = train_rows[ti]
                nb = {
                    "rank": rank,
                    "train_index": ti,
                    "patient_id": patient_id(tr),
                    "hadm_id": hadm_id(tr),
                    "similarity": score,
                    "true_outcome": label(tr, task),
                    "history_document": clip(str(tr.get("history_document") or ""), args.max_similar_history_chars),
                    "clinical_note": train_notes.get(hadm_id(tr), ""),
                }
                sim_rows.append(nb)
                retrieval_records.append({k: nb[k] for k in ["rank", "train_index", "patient_id", "hadm_id", "similarity", "true_outcome"]})
            prompt_case = {
                "history_document": hist,
                "clinical_note": note,
            }
            out_row = {
                "case_number": case["case_number"],
                "source_test_index": case.get("source_test_index"),
                "patient_id": int(case["patient_id"]),
                "hadm_id": int(case["encounter_id"]),
                "gold": int(case["true_outcome"]),
                "p_lr": float(case["clmbr_lr_probability"]),
                "clmbr_lr_logit": float(case["clmbr_lr_logit"]),
                "method": "vanilla_text_rag_tfidf_top5",
                "user_prompt": build_prompt(task_meta, prompt_case, sim_rows),
            }
            pf.write(json.dumps(out_row, ensure_ascii=False, separators=(",", ":")) + "\n")
            rf.write(
                json.dumps(
                    {
                        "case_number": case["case_number"],
                        "patient_id": int(case["patient_id"]),
                        "hadm_id": int(case["encounter_id"]),
                        "gold": int(case["true_outcome"]),
                        "top5": retrieval_records,
                    },
                    ensure_ascii=False,
                    separators=(",", ":"),
                )
                + "\n"
            )

    manifest = {
        "experiment": "vanilla_text_rag_tfidf_top5",
        "task_key": args.task_key,
        "task": task,
        "case_index": str(case_index),
        "out_dir": str(out_dir),
        "prompt_path": str(prompt_path),
        "retrieval_path": str(retrieval_path),
        "n_cases": len(cases),
        "n_train_rows": len(train_rows),
        "top_k": args.top_k,
        "tfidf": {
            "max_features": args.max_features,
            "min_df": args.min_df,
            "ngram_range": [1, 2],
            "sublinear_tf": True,
            "source_text": "long history_document event/code-description text",
        },
        "model_visible_retrieval_fields": [
            "retrieved patient history document",
            "retrieved patient discharge summary",
            "retrieved patient outcome",
        ],
        "model_hidden_retrieval_fields": [
            "TF-IDF cosine similarity score",
            "CLMBR similarity score",
            "CLMBR/GPT logits",
        ],
        "note": "Prepared only. No GPT inference submitted by this script.",
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print("[6/6] done", flush=True)
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
