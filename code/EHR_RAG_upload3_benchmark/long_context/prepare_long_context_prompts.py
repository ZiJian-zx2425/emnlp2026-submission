#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


ROOT = Path("/path/to/project")

TASKS = {
    "readmission30": {
        "case_index": ROOT / "final_result/admissionv4_readmission_test2000_docs/case_index.jsonl",
        "out_dir": ROOT / "final_result/benchmark/long_context/readmission30_test2000",
        "task_name": "30-day readmission",
        "positive": "readmission within 30 days after discharge",
        "negative": "no readmission within 30 days after discharge",
        "question": "Will this patient be readmitted within 30 days after discharge?",
    },
    "mortality30": {
        "case_index": ROOT / "final_result/admissionv4_mortality30_test2000_docs/case_index.jsonl",
        "out_dir": ROOT / "final_result/benchmark/long_context/mortality30_test2000",
        "task_name": "30-day post-discharge mortality",
        "positive": "death within 30 days after discharge",
        "negative": "survival beyond 30 days after discharge",
        "question": "Will this patient die within 30 days after discharge?",
    },
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--task-key", choices=sorted(TASKS), required=True)
    p.add_argument("--case-index", type=Path, default=None)
    p.add_argument("--out-dir", type=Path, default=None)
    p.add_argument("--max-history-chars", type=int, default=0)
    p.add_argument("--max-note-chars", type=int, default=0)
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


def extract_current_history_and_note(case_md_path: Path) -> tuple[str, str]:
    text = case_md_path.read_text(encoding="utf-8")
    return (
        fenced_block(text, "## History Document", "## Clinical Note"),
        fenced_block(text, "## Clinical Note", "# Similar Patients"),
    )


def build_prompt(task_meta: dict[str, str], history: str, note: str) -> str:
    return "\n\n".join(
        [
            "[TASK]",
            f"Clinical prediction task: {task_meta['task_name']}.",
            task_meta["question"],
            "Label definition:",
            f"- 0 = {task_meta['negative']}",
            f"- 1 = {task_meta['positive']}",
            "",
            "[CURRENT PATIENT HISTORY DOCUMENT]",
            history,
            "",
            "[CURRENT PATIENT DISCHARGE SUMMARY]",
            note,
            "",
            (
                "Based only on the current patient's history document and discharge summary above, "
                "estimate the probability of label 1. Also provide a binary decision and your certainty.\n\n"
                "Output ONLY a JSON:\n"
                '{"p_gpt": <0.00 to 1.00>, "decision": <0 or 1>, "certainty": <0.00 to 1.00>}'
            ),
        ]
    )


def main() -> None:
    args = parse_args()
    task_meta = TASKS[args.task_key]
    case_index = args.case_index or task_meta["case_index"]
    out_dir = args.out_dir or task_meta["out_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)

    cases = read_jsonl(case_index)
    prompt_path = out_dir / "prompts_variant_a.jsonl"
    detail_path = out_dir / "case_prompt_index.jsonl"

    with prompt_path.open("w", encoding="utf-8") as pf, detail_path.open("w", encoding="utf-8") as df:
        for case in cases:
            history, note = extract_current_history_and_note(Path(case["document_path"]))
            history = clip(history, args.max_history_chars)
            note = clip(note, args.max_note_chars)
            prompt = build_prompt(task_meta, history, note)
            out_row = {
                "case_number": case["case_number"],
                "source_test_index": case.get("source_test_index"),
                "patient_id": int(case["patient_id"]),
                "hadm_id": int(case["encounter_id"]),
                "gold": int(case["true_outcome"]),
                "p_lr": float(case["clmbr_lr_probability"]),
                "clmbr_lr_logit": float(case["clmbr_lr_logit"]),
                "method": "long_context_current_history_plus_discharge",
                "user_prompt": prompt,
            }
            pf.write(json.dumps(out_row, ensure_ascii=False, separators=(",", ":")) + "\n")
            df.write(
                json.dumps(
                    {
                        "case_number": case["case_number"],
                        "patient_id": int(case["patient_id"]),
                        "hadm_id": int(case["encounter_id"]),
                        "gold": int(case["true_outcome"]),
                        "history_chars": len(history),
                        "note_chars": len(note),
                        "prompt_chars": len(prompt),
                    },
                    ensure_ascii=False,
                    separators=(",", ":"),
                )
                + "\n"
            )

    manifest = {
        "experiment": "long_context_current_history_plus_discharge",
        "task_key": args.task_key,
        "case_index": str(case_index),
        "out_dir": str(out_dir),
        "prompt_path": str(prompt_path),
        "case_prompt_index": str(detail_path),
        "n_cases": len(cases),
        "max_history_chars": args.max_history_chars,
        "max_note_chars": args.max_note_chars,
        "note": "Prepared only. No GPT inference submitted by this script.",
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
