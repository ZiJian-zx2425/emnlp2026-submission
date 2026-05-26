#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import gzip
import json
import random
import re
from pathlib import Path
from typing import Any


ROOT = Path("/path/to/project")
NOTES_PATH = Path(
    "/path/to/restricted_data/MIMICIVnotes/physionet.org/files/mimic-iv-note/2.2/note/discharge.csv.gz"
)

TASKS = {
    "readmission30_2000": {
        "case_index": ROOT / "final_result/admissionv4_readmission_test2000_docs/case_index.jsonl",
        "out_root": ROOT / "final_result/ablation_large/readmission30_2000",
        "endpoint": "30-day readmission",
        "instruction": "your own probability estimate of 30-day readmission (0.00 to 1.00)",
        "decision": "1 means predict readmission within 30 days; 0 means predict no readmission within 30 days.",
        "similar_outcome": "30-day readmission outcome",
    },
    "mortality30_2000plus": {
        "case_index": ROOT / "final_result/admissionv4_mortality30_2000plus_docs/case_index.jsonl",
        "out_root": ROOT / "final_result/ablation_large/mortality30_2000plus",
        "endpoint": "death within 30 days after discharge",
        "instruction": "your own probability estimate of death within 30 days after discharge (0.00 to 1.00)",
        "decision": "1 means predict death within 30 days after discharge; 0 means predict survival beyond 30 days after discharge.",
        "similar_outcome": "30-day post-discharge mortality outcome",
    },
}

ABLATIONS = {
    "no_similar_no_logits": (
        "Remove both similar-patient evidence and CLMBR-LR logits/probability; keep current history and current discharge note."
    ),
    "no_discharge_notes": (
        "Remove discharge-note text; keep current history and similar-patient one-line similarity/outcome metadata; no CLMBR-LR logits."
    ),
    "random_rag_no_logits": (
        "Replace top similar patients with seeded random retrieved patients; include outcome labels but no similarity scores and no CLMBR-LR logits."
    ),
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--task-key", choices=sorted(TASKS), required=True)
    p.add_argument("--ablation", choices=sorted(ABLATIONS), required=True)
    p.add_argument("--case-index", type=Path, default=None)
    p.add_argument("--out-root", type=Path, default=None)
    p.add_argument("--notes-path", type=Path, default=NOTES_PATH)
    p.add_argument("--top-k", type=int, default=5)
    p.add_argument("--seed", type=int, default=2026052101)
    p.add_argument("--limit", type=int, default=0)
    return p.parse_args()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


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
    return text[block_start:block_end].rstrip()


def extract_current_history(case_md: str) -> str:
    return fenced_block(case_md, "## History Document", "## Clinical Note")


def stream_notes(notes_path: Path, needed_hadm: set[int]) -> dict[int, str]:
    notes: dict[int, tuple[str, str]] = {}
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
            prior = notes.get(hadm)
            if prior is None or storetime >= prior[0]:
                notes[hadm] = (storetime, row.get("text") or "")
    return {hadm: text for hadm, (_storetime, text) in notes.items()}


def format_metadata_neighbors(task_meta: dict[str, str], neighbors: list[dict[str, Any]]) -> str:
    parts = ["[SIMILAR PATIENTS]"]
    for nb in neighbors:
        parts.append(
            (
                f"Similar Patient {int(nb['rank'])} "
                f"(cosine similarity: {float(nb['similarity']):.3f}, "
                f"{task_meta['similar_outcome']}: {int(nb['true_outcome'])})"
            )
        )
    return "\n\n".join(parts)


def format_random_neighbors(task_meta: dict[str, str], neighbors: list[dict[str, Any]], notes: dict[int, str]) -> str:
    parts = ["[RANDOM RETRIEVED PATIENTS]"]
    for i, nb in enumerate(neighbors, start=1):
        text = notes.get(int(nb["encounter_id"]), "")
        parts.append(
            "\n".join(
                [
                    f"Random Patient {i} ({task_meta['similar_outcome']}: {int(nb['true_outcome'])})",
                    "Discharge Summary:",
                    text,
                ]
            )
        )
    return "\n\n".join(parts)


def instruction_block(task_meta: dict[str, str]) -> str:
    return "\n".join(
        [
            "Based on all the information above, provide:",
            f"- p_gpt: {task_meta['instruction']}",
            f"- decision: your binary prediction for {task_meta['endpoint']}. {task_meta['decision']}",
            "- certainty: how certain you are about the binary decision (0.00 to 1.00)",
            "",
            'Output ONLY a JSON:\n{"p_gpt": <0.00 to 1.00>, "decision": <0 or 1>, "certainty": <0.00 to 1.00>}',
        ]
    )


def build_prompt(
    task_meta: dict[str, str],
    ablation: str,
    case: dict[str, Any],
    current_note: str,
    random_neighbors: list[dict[str, Any]],
    random_notes: dict[int, str],
) -> str:
    sections: list[str] = ["[PATIENT HISTORY DOCUMENT]", case["history_document"]]
    if ablation == "no_similar_no_logits":
        sections.extend(["[DISCHARGE SUMMARY]", current_note])
    elif ablation == "no_discharge_notes":
        sections.append(format_metadata_neighbors(task_meta, case["top5"]))
    elif ablation == "random_rag_no_logits":
        sections.extend(["[DISCHARGE SUMMARY]", current_note])
        sections.append(format_random_neighbors(task_meta, random_neighbors, random_notes))
    else:
        raise ValueError(ablation)
    sections.append(instruction_block(task_meta))
    return "\n\n".join(sections)


def main() -> None:
    args = parse_args()
    task_meta = TASKS[args.task_key]
    case_index = args.case_index or task_meta["case_index"]
    out_root = args.out_root or task_meta["out_root"]
    out_dir = out_root / args.ablation
    out_dir.mkdir(parents=True, exist_ok=True)

    cases = read_jsonl(case_index)
    if args.limit:
        cases = cases[: args.limit]

    case_by_hadm = {int(row["encounter_id"]): row for row in cases}
    candidate_by_hadm: dict[int, dict[str, Any]] = {}
    for row in cases:
        for nb in row.get("top30", []):
            candidate_by_hadm[int(nb["encounter_id"])] = nb
    random_candidates = list(candidate_by_hadm.values())

    needed_hadm = {int(row["encounter_id"]) for row in cases}
    if args.ablation == "random_rag_no_logits":
        needed_hadm |= {int(nb["encounter_id"]) for nb in random_candidates}
    notes = stream_notes(args.notes_path, needed_hadm)

    rng = random.Random(args.seed)
    prompts: list[dict[str, Any]] = []
    random_map: list[dict[str, Any]] = []
    missing_current_notes = 0
    missing_random_notes = 0

    for row in cases:
        hadm = int(row["encounter_id"])
        current_note = notes.get(hadm, "")
        if not current_note:
            missing_current_notes += 1
        case_md = Path(row["document_path"]).read_text(encoding="utf-8")
        case = {
            "case_number": int(row["case_number"]),
            "source_test_index": row.get("source_test_index"),
            "patient_id": int(row["patient_id"]),
            "hadm_id": hadm,
            "gold": int(row["true_outcome"]),
            "p_lr": float(row["clmbr_lr_probability"]),
            "clmbr_lr_logit": float(row["clmbr_lr_logit"]),
            "history_document": extract_current_history(case_md),
            "top5": row.get("top5", [])[: args.top_k],
        }

        random_neighbors: list[dict[str, Any]] = []
        if args.ablation == "random_rag_no_logits":
            excluded = {hadm}
            pool = [nb for nb in random_candidates if int(nb["encounter_id"]) not in excluded]
            random_neighbors = rng.sample(pool, k=min(args.top_k, len(pool)))
            missing_random_notes += sum(1 for nb in random_neighbors if int(nb["encounter_id"]) not in notes)
            random_map.append(
                {
                    "case_number": case["case_number"],
                    "source_hadm": hadm,
                    "random_hadm": [int(nb["encounter_id"]) for nb in random_neighbors],
                    "random_outcomes": [int(nb["true_outcome"]) for nb in random_neighbors],
                }
            )

        prompts.append(
            {
                "case_number": case["case_number"],
                "source_test_index": case["source_test_index"],
                "patient_id": case["patient_id"],
                "hadm_id": case["hadm_id"],
                "gold": case["gold"],
                "p_lr": case["p_lr"],
                "clmbr_lr_logit": case["clmbr_lr_logit"],
                "ablation": args.ablation,
                "user_prompt": build_prompt(task_meta, args.ablation, case, current_note, random_neighbors, notes),
            }
        )

    prompt_path = out_dir / "prompts_variant_a.jsonl"
    with prompt_path.open("w", encoding="utf-8") as f:
        for row in prompts:
            f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    if random_map:
        with (out_dir / "random_neighbor_map.jsonl").open("w", encoding="utf-8") as f:
            for row in random_map:
                f.write(json.dumps(row, separators=(",", ":")) + "\n")

    manifest = {
        "experiment": "large_variant_a_ablation_prompts",
        "task_key": args.task_key,
        "ablation": args.ablation,
        "description": ABLATIONS[args.ablation],
        "case_index": str(case_index),
        "out_dir": str(out_dir),
        "prompt_path": str(prompt_path),
        "notes_path": str(args.notes_path),
        "top_k": args.top_k,
        "seed": args.seed,
        "n_prompts": len(prompts),
        "missing_current_notes": missing_current_notes,
        "missing_random_notes": missing_random_notes,
        "candidate_random_patients": len(random_candidates),
        "parser_variant": "A",
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
