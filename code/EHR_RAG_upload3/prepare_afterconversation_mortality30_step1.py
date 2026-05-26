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
CASE_INDEX = ROOT / "final_result/admissionv4_mortality30_test500_docs/case_index.jsonl"
NOTES_PATH = Path(
    "/path/to/restricted_data/MIMICIVnotes/physionet.org/files/mimic-iv-note/2.2/note/discharge.csv.gz"
)
OUT_DIR = ROOT / "final_result_afterconversation/mortality30_step1"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--case-index", type=Path, default=CASE_INDEX)
    p.add_argument("--notes-path", type=Path, default=NOTES_PATH)
    p.add_argument("--out-dir", type=Path, default=OUT_DIR)
    p.add_argument("--top-k", type=int, default=5)
    return p.parse_args()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open() as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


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
    if end_heading:
        end_limit = text.find(end_heading, block_start)
        search_until = len(text) if end_limit < 0 else end_limit
    else:
        search_until = len(text)
    block_end = text.find("```", block_start, search_until)
    if block_end < 0:
        return ""
    return text[block_start:block_end].rstrip()


def extract_current_history(case_md: str) -> str:
    return fenced_block(case_md, "## History Document", "## Clinical Note")


def extract_top5_neighbor_history(case_md: str) -> dict[int, str]:
    top5_start = case_md.find("# Similar Patients: Top 5")
    top10_start = case_md.find("# Similar Patients: Top 10")
    if top5_start < 0:
        return {}
    top5_text = case_md[top5_start : top10_start if top10_start >= 0 else len(case_md)]
    chunks = re.split(r"\n### Similar Patient Rank ", top5_text)
    out: dict[int, str] = {}
    for chunk in chunks[1:]:
        hadm_match = re.search(r"\n- encounter_id: (\d+)\n", chunk)
        if not hadm_match:
            continue
        hadm = int(hadm_match.group(1))
        hist = fenced_block("### Similar Patient Rank " + chunk, "History document:", "Clinical note:")
        out[hadm] = hist
    return out


def stream_discharge_notes(notes_path: Path, needed_hadm: set[int]) -> dict[int, dict[str, Any]]:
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
                    "note_type": row.get("note_type"),
                    "note_seq": row.get("note_seq"),
                    "charttime": row.get("charttime"),
                    "storetime": storetime,
                    "text": row.get("text") or "",
                }
    return notes


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def build_similar_prompt_block(similar_rows: list[dict[str, Any]]) -> str:
    parts = ["[SIMILAR PATIENTS]"]
    for nb in similar_rows:
        parts.append(
            "\n".join(
                [
                    (
                        f"Similar Patient {nb['rank']} "
                        f"(cosine similarity: {float(nb['similarity']):.3f}, "
                        f"30-day post-discharge mortality outcome: {int(nb['true_outcome'])})"
                    ),
                    f"Source: {nb['note_source']}",
                    "Discharge Summary:" if nb["note_source"] == "discharge_summary" else "Fallback History Document:",
                    nb["text"],
                ]
            )
        )
    return "\n\n".join(parts)


def prompt_a(case: dict[str, Any], current_note: str, similar_rows: list[dict[str, Any]]) -> str:
    return "\n\n".join(
        [
            "[PATIENT HISTORY DOCUMENT]",
            case["history_document"],
            "[DISCHARGE SUMMARY]",
            current_note,
            build_similar_prompt_block(similar_rows),
            (
                "Based on all the information above, estimate the probability that this patient "
                "will die within 30 days after discharge. Also provide a binary decision and "
                "your certainty in that decision.\n\n"
                "Definitions:\n"
                "- decision: 1 means predict death within 30 days after discharge; "
                "0 means predict survival beyond 30 days after discharge.\n"
                "- certainty: your confidence in the binary decision, from 0.00 to 1.00.\n\n"
                'Output ONLY a JSON:\n'
                '{"p_gpt": <0.00 to 1.00>, "decision": <0 or 1>, "certainty": <0.00 to 1.00>}'
            ),
        ]
    )


def prompt_b(case: dict[str, Any], current_note: str, similar_rows: list[dict[str, Any]]) -> str:
    return "\n\n".join(
        [
            "[PATIENT HISTORY DOCUMENT]",
            case["history_document"],
            "[DISCHARGE SUMMARY]",
            current_note,
            "[CLMBR-LR PREDICTION]",
            (
                "A strong clinical baseline model (CLMBR-LR, trained on structured EHR codes) "
                "predicts this patient's probability of death within 30 days after discharge as: "
                f"{float(case['clmbr_lr_probability']):.4f}"
            ),
            build_similar_prompt_block(similar_rows),
            (
                "Based on all the information above, provide:\n"
                "- p_gpt: your own probability estimate of death within 30 days after discharge (0.00 to 1.00)\n"
                "- w: how much weight should be given to the CLMBR-LR prediction (0.00 to 1.00)\n"
                "  w = 1.0 means fully trust CLMBR-LR, w = 0.0 means fully trust your own estimate.\n"
                "  The final prediction will be calculated as: p_final = w * p_lr + (1 - w) * p_gpt\n\n"
                'Output ONLY a JSON:\n{"p_gpt": <0.00 to 1.00>, "w": <0.00 to 1.00>}'
            ),
        ]
    )


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    cases_raw = read_jsonl(args.case_index)
    needed_hadm: set[int] = set()
    for row in cases_raw:
        needed_hadm.add(int(row["encounter_id"]))
        for nb in row.get("top5", [])[: args.top_k]:
            needed_hadm.add(int(nb["encounter_id"]))

    notes = stream_discharge_notes(args.notes_path, needed_hadm)

    patient_list_path = args.out_dir / "patient_list.csv"
    with patient_list_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["patient_id", "hadm_id"])
        writer.writeheader()
        for row in cases_raw:
            writer.writerow({"patient_id": row["patient_id"], "hadm_id": row["encounter_id"]})

    current_cases: list[dict[str, Any]] = []
    current_notes_rows: list[dict[str, Any]] = []
    similar_notes_rows: list[dict[str, Any]] = []
    prompts_a: list[dict[str, Any]] = []
    prompts_b: list[dict[str, Any]] = []
    current_match = 0
    current_missing = 0
    similar_match = 0
    similar_fallback = 0

    for row in cases_raw:
        case_md = Path(row["document_path"]).read_text(encoding="utf-8")
        history_document = extract_current_history(case_md)
        fallback_by_hadm = extract_top5_neighbor_history(case_md)
        hadm = int(row["encounter_id"])
        current_note_obj = notes.get(hadm)
        has_current_note = current_note_obj is not None
        if has_current_note:
            current_match += 1
        else:
            current_missing += 1
        current_note_text = current_note_obj["text"] if current_note_obj else ""

        case = {
            "case_number": row["case_number"],
            "source_test_index": row["source_test_index"],
            "patient_id": int(row["patient_id"]),
            "hadm_id": hadm,
            "gold": int(row["true_outcome"]),
            "clmbr_lr_logit": float(row["clmbr_lr_logit"]),
            "clmbr_lr_probability": float(row["clmbr_lr_probability"]),
            "admission_time": row.get("admission_time"),
            "discharge_time": row.get("discharge_time"),
            "prediction_time": row.get("prediction_time"),
            "case_dir": row.get("case_dir"),
            "document_path": row.get("document_path"),
            "history_document": history_document,
            "top5": row.get("top5", [])[: args.top_k],
            "has_discharge_note": has_current_note,
        }
        current_cases.append(case)
        current_notes_rows.append(
            {
                "case_number": case["case_number"],
                "patient_id": case["patient_id"],
                "hadm_id": hadm,
                "has_note": has_current_note,
                "note": current_note_obj if current_note_obj else None,
            }
        )

        similar_for_prompt: list[dict[str, Any]] = []
        similar_for_file: list[dict[str, Any]] = []
        for nb in row.get("top5", [])[: args.top_k]:
            nb_hadm = int(nb["encounter_id"])
            nb_note = notes.get(nb_hadm)
            if nb_note:
                nb_text = nb_note["text"]
                note_source = "discharge_summary"
                similar_match += 1
            else:
                nb_text = fallback_by_hadm.get(nb_hadm, "")
                note_source = "history_document_fallback"
                similar_fallback += 1
            nb_rec = {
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
                "note": nb_note,
            }
            similar_for_file.append(nb_rec)
            prompt_rec = dict(nb_rec)
            prompt_rec.pop("note", None)
            similar_for_prompt.append(prompt_rec)

        similar_notes_rows.append(
            {
                "case_number": case["case_number"],
                "patient_id": case["patient_id"],
                "hadm_id": hadm,
                "similar_top5": similar_for_file,
            }
        )

        if has_current_note:
            base = {
                "case_number": case["case_number"],
                "source_test_index": case["source_test_index"],
                "patient_id": case["patient_id"],
                "hadm_id": hadm,
                "gold": case["gold"],
                "p_lr": case["clmbr_lr_probability"],
                "clmbr_lr_logit": case["clmbr_lr_logit"],
                "has_note": True,
            }
            prompts_a.append({**base, "user_prompt": prompt_a(case, current_note_text, similar_for_prompt)})
            prompts_b.append({**base, "user_prompt": prompt_b(case, current_note_text, similar_for_prompt)})

    write_jsonl(args.out_dir / "current_cases.jsonl", current_cases)
    write_jsonl(args.out_dir / "current_discharge_notes.jsonl", current_notes_rows)
    write_jsonl(args.out_dir / "similar_top5_notes.jsonl", similar_notes_rows)
    write_jsonl(args.out_dir / "prompts_variant_a.jsonl", prompts_a)
    write_jsonl(args.out_dir / "prompts_variant_b.jsonl", prompts_b)

    report = {
        "task": "MortalityNextAdmission",
        "endpoint": "30-day post-discharge mortality",
        "case_index": str(args.case_index),
        "notes_path": str(args.notes_path),
        "out_dir": str(args.out_dir),
        "n_cases": len(cases_raw),
        "top_k": args.top_k,
        "unique_hadm_requested": len(needed_hadm),
        "unique_hadm_notes_found": len(notes),
        "current_note_matched": current_match,
        "current_note_missing": current_missing,
        "similar_note_matched": similar_match,
        "similar_history_document_fallback": similar_fallback,
        "prompts_variant_a": len(prompts_a),
        "prompts_variant_b": len(prompts_b),
        "outputs": {
            "patient_list": str(patient_list_path),
            "current_cases": str(args.out_dir / "current_cases.jsonl"),
            "current_discharge_notes": str(args.out_dir / "current_discharge_notes.jsonl"),
            "similar_top5_notes": str(args.out_dir / "similar_top5_notes.jsonl"),
            "prompts_variant_a": str(args.out_dir / "prompts_variant_a.jsonl"),
            "prompts_variant_b": str(args.out_dir / "prompts_variant_b.jsonl"),
        },
    }
    (args.out_dir / "note_match_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
