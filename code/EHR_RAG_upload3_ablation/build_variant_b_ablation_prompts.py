#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import gzip
import json
import re
from pathlib import Path
from typing import Any


ROOT = Path("/path/to/project")
NOTES_PATH = Path(
    "/path/to/restricted_data/MIMICIVnotes/physionet.org/files/mimic-iv-note/2.2/note/discharge.csv.gz"
)

TASKS = {
    "readmission30": {
        "case_index": ROOT / "final_result/admissionv4_readmission_test2000_docs/case_index.jsonl",
        "out_dir": ROOT / "final_result/ablation/readmission30_test2000",
        "task_name": "30-day readmission",
        "endpoint": "30-day readmission",
        "p_lr_text": "30-day readmission probability",
        "similar_outcome": "30-day readmission outcome",
        "p_gpt_instruction": "your own probability estimate of 30-day readmission (0.00 to 1.00)",
    },
    "mortality30": {
        "case_index": ROOT / "final_result/admissionv4_mortality30_test2000_docs/case_index.jsonl",
        "out_dir": ROOT / "final_result/ablation/mortality30_test2000",
        "task_name": "30-day post-discharge mortality",
        "endpoint": "death within 30 days after discharge",
        "p_lr_text": "probability of death within 30 days after discharge",
        "similar_outcome": "30-day post-discharge mortality outcome",
        "p_gpt_instruction": "your own probability estimate of death within 30 days after discharge (0.00 to 1.00)",
    },
}

ABLATIONS = {
    "no_similar_patients": "Remove the entire similar-patient section.",
    "similar_metadata_only": "Keep similar patient score/outcome metadata but remove similar patient history and note text.",
    "no_clmbr_lr": "Remove CLMBR-LR probability/logit information from the prompt.",
    "no_history_document": "Remove the target patient's history document but keep discharge note and other evidence.",
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--task-key", choices=sorted(TASKS), required=True)
    p.add_argument("--case-index", type=Path, default=None)
    p.add_argument("--notes-path", type=Path, default=NOTES_PATH)
    p.add_argument("--out-dir", type=Path, default=None)
    p.add_argument("--ablations", nargs="+", choices=sorted(ABLATIONS), default=sorted(ABLATIONS))
    p.add_argument("--top-k", type=int, default=5)
    p.add_argument("--max-current-note-chars", type=int, default=0)
    p.add_argument("--max-similar-note-chars", type=int, default=0)
    p.add_argument("--max-history-chars", type=int, default=0)
    p.add_argument("--limit", type=int, default=0)
    return p.parse_args()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def clip(text: str | None, max_chars: int) -> str:
    s = str(text or "")
    if max_chars and len(s) > max_chars:
        return s[:max_chars].rstrip() + "\n[truncated]"
    return s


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


def extract_current_history(case_md: str) -> str:
    return fenced_block(case_md, "## History Document", "## Clinical Note")


def stream_discharge_notes(notes_path: Path, needed_hadm: set[int], max_chars: int) -> dict[int, dict[str, Any]]:
    notes: dict[int, dict[str, Any]] = {}
    with gzip.open(notes_path, "rt", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                hadm = int(row.get("hadm_id") or "")
            except ValueError:
                continue
            if hadm not in needed_hadm:
                continue
            storetime = row.get("storetime") or ""
            prev = notes.get(hadm)
            if prev is None or storetime >= str(prev.get("storetime") or ""):
                notes[hadm] = {
                    "hadm_id": hadm,
                    "subject_id": row.get("subject_id"),
                    "note_id": row.get("note_id"),
                    "storetime": storetime,
                    "text": clip(row.get("text") or "", max_chars),
                }
    return notes


def build_similar_block(
    task_meta: dict[str, str],
    similar_rows: list[dict[str, Any]],
    ablation: str,
) -> str:
    if ablation == "no_similar_patients":
        return ""
    parts = ["[SIMILAR PATIENTS]"]
    for nb in similar_rows:
        header = (
            f"Similar Patient {nb['rank']} "
            f"(cosine similarity: {float(nb['similarity']):.3f}, "
            f"{task_meta['similar_outcome']}: {int(nb['true_outcome'])})"
        )
        if ablation == "similar_metadata_only":
            parts.append(header)
        else:
            parts.append(
                "\n".join(
                    [
                        header,
                        f"Source: {nb['note_source']}",
                        "Discharge Summary:" if nb["note_source"] == "discharge_summary" else "Fallback History Document:",
                        nb["text"],
                    ]
                )
            )
    return "\n\n".join(parts)


def build_prompt(
    task_meta: dict[str, str],
    case: dict[str, Any],
    current_note: str,
    similar_rows: list[dict[str, Any]],
    ablation: str,
) -> str:
    sections: list[str] = []
    if ablation != "no_history_document":
        sections.extend(["[PATIENT HISTORY DOCUMENT]", case["history_document"]])
    sections.extend(["[DISCHARGE SUMMARY]", current_note])
    if ablation != "no_clmbr_lr":
        sections.extend(
            [
                "[CLMBR-LR PREDICTION]",
                (
                    "A strong clinical baseline model (CLMBR-LR, trained on structured EHR codes) "
                    f"predicts this patient's {task_meta['p_lr_text']} as: "
                    f"{float(case['p_lr']):.4f}"
                ),
            ]
        )
    similar_block = build_similar_block(task_meta, similar_rows, ablation)
    if similar_block:
        sections.append(similar_block)
    if ablation == "no_clmbr_lr":
        sections.append(
            "\n".join(
                [
                    "Based on all the information above, provide:",
                    f"- p_gpt: {task_meta['p_gpt_instruction']}",
                    f"- decision: your binary prediction for {task_meta['endpoint']} (1=yes, 0=no)",
                    "- certainty: how certain you are about the binary decision (0.00 to 1.00)",
                    "",
                    'Output ONLY a JSON:\n{"p_gpt": <0.00 to 1.00>, "decision": <0 or 1>, "certainty": <0.00 to 1.00>}',
                ]
            )
        )
    else:
        sections.append(
            "\n".join(
                [
                    "Based on all the information above, provide:",
                    f"- p_gpt: {task_meta['p_gpt_instruction']}",
                    "- w: how much weight should be given to the CLMBR-LR prediction (0.00 to 1.00)",
                    "  w = 1.0 means fully trust CLMBR-LR, w = 0.0 means fully trust your own estimate.",
                    "  The final prediction will be calculated as: p_final = w * p_lr + (1 - w) * p_gpt",
                    "",
                    'Output ONLY a JSON:\n{"p_gpt": <0.00 to 1.00>, "w": <0.00 to 1.00>}',
                ]
            )
        )
    return "\n\n".join(sections)


def main() -> None:
    args = parse_args()
    task_meta = TASKS[args.task_key]
    case_index = args.case_index or task_meta["case_index"]
    out_dir = args.out_dir or task_meta["out_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)

    cases_raw = read_jsonl(case_index)
    if args.limit:
        cases_raw = cases_raw[: args.limit]
    needed_hadm: set[int] = set()
    for row in cases_raw:
        needed_hadm.add(int(row["encounter_id"]))
        for nb in row.get("top5", [])[: args.top_k]:
            needed_hadm.add(int(nb["encounter_id"]))

    max_note_chars = max(args.max_current_note_chars, args.max_similar_note_chars)
    notes = stream_discharge_notes(args.notes_path, needed_hadm, max_note_chars)

    per_ablation: dict[str, list[dict[str, Any]]] = {ab: [] for ab in args.ablations}
    missing_current_notes = 0
    missing_similar_notes = 0

    for row in cases_raw:
        hadm = int(row["encounter_id"])
        current_note_obj = notes.get(hadm)
        if not current_note_obj:
            missing_current_notes += 1
            continue
        case_md = Path(row["document_path"]).read_text(encoding="utf-8")
        history = clip(extract_current_history(case_md), args.max_history_chars)
        current_note = clip(current_note_obj["text"], args.max_current_note_chars)
        base_case = {
            "case_number": int(row["case_number"]),
            "source_test_index": row.get("source_test_index"),
            "patient_id": int(row["patient_id"]),
            "hadm_id": hadm,
            "gold": int(row["true_outcome"]),
            "p_lr": float(row["clmbr_lr_probability"]),
            "clmbr_lr_logit": float(row["clmbr_lr_logit"]),
            "history_document": history,
        }
        similar_rows: list[dict[str, Any]] = []
        for nb in row.get("top5", [])[: args.top_k]:
            nb_hadm = int(nb["encounter_id"])
            nb_note = notes.get(nb_hadm)
            if nb_note:
                nb_text = clip(nb_note["text"], args.max_similar_note_chars)
                note_source = "discharge_summary"
            else:
                nb_text = ""
                note_source = "missing"
                missing_similar_notes += 1
            similar_rows.append(
                {
                    "rank": int(nb["rank"]),
                    "train_index": int(nb["train_index"]),
                    "patient_id": int(nb["patient_id"]),
                    "hadm_id": nb_hadm,
                    "similarity": float(nb["similarity"]),
                    "true_outcome": int(nb["true_outcome"]),
                    "clmbr_lr_logit": float(nb["clmbr_lr_logit"]),
                    "clmbr_lr_probability": float(nb["clmbr_lr_probability"]),
                    "note_source": note_source,
                    "text": nb_text,
                }
            )
        for ab in args.ablations:
            prompt = build_prompt(task_meta, base_case, current_note, similar_rows, ab)
            per_ablation[ab].append(
                {
                    "case_number": base_case["case_number"],
                    "source_test_index": base_case["source_test_index"],
                    "patient_id": base_case["patient_id"],
                    "hadm_id": base_case["hadm_id"],
                    "gold": base_case["gold"],
                    "p_lr": base_case["p_lr"],
                    "clmbr_lr_logit": base_case["clmbr_lr_logit"],
                    "ablation": ab,
                    "user_prompt": prompt,
                }
            )

    outputs = {}
    for ab, rows in per_ablation.items():
        ab_dir = out_dir / ab
        ab_dir.mkdir(parents=True, exist_ok=True)
        prompt_path = ab_dir / "prompts_variant_b.jsonl"
        with prompt_path.open("w", encoding="utf-8") as f:
            for rec in rows:
                f.write(json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n")
        outputs[ab] = {
            "prompt_path": str(prompt_path),
            "n_prompts": len(rows),
            "description": ABLATIONS[ab],
        }

    manifest = {
        "experiment": "variant_b_ablation_prompts",
        "task_key": args.task_key,
        "case_index": str(case_index),
        "notes_path": str(args.notes_path),
        "out_dir": str(out_dir),
        "top_k": args.top_k,
        "limit": args.limit,
        "ablation_descriptions": ABLATIONS,
        "outputs": outputs,
        "missing_current_notes": missing_current_notes,
        "missing_similar_notes": missing_similar_notes,
        "note": "Prepared only. No GPT inference submitted by this script.",
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
