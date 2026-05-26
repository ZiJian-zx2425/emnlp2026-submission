#!/usr/bin/env python3
from __future__ import annotations

import json
from pathlib import Path


TASKS = {
    "readmission30_grape": Path("/path/to/project/final_result/benchmark/GRAPE/readmission30_test5000/similar_top5_embedding_notes.jsonl"),
    "mortality30_grape": Path("/path/to/project/final_result/benchmark/GRAPE/mortality30_2000plus_test5000_refined_hidden128/similar_top5_embedding_notes.jsonl"),
    "readmission30_kare_clinlf": Path("/path/to/project/final_result/benchmark/Kare/readmission30_test5000/kare_clinical_longformer_context_retrieval_top5.jsonl"),
    "mortality30_kare_clinlf": Path("/path/to/project/final_result/benchmark/Kare/mortality30_2000plus_test5000/kare_clinical_longformer_context_retrieval_top5.jsonl"),
    "readmission30_bm25": Path("/path/to/project/final_result/benchmark/medical Retrieval/readmission30_test5000/bm25_top5_retrieval.jsonl"),
    "mortality30_bm25": Path("/path/to/project/final_result/benchmark/medical Retrieval/mortality30_2000plus_test5000/bm25_top5_retrieval.jsonl"),
}
OUT = Path(__file__).with_name("retrieval_self_patient_overlap_audit.json")


def iter_jsonl(path: Path):
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def top_rows(row: dict) -> list[dict]:
    return list(row.get("similar_top5") or row.get("top5") or [])


def audit(path: Path) -> dict:
    total = 0
    overlap_cases = []
    for row in iter_jsonl(path):
        total += 1
        current_pid = int(row["patient_id"])
        matches = []
        for nb in top_rows(row)[:5]:
            nb_pid = int(nb["patient_id"])
            if nb_pid == current_pid:
                matches.append(
                    {
                        "rank": nb.get("rank"),
                        "patient_id": nb_pid,
                        "encounter_id": nb.get("encounter_id", nb.get("hadm_id")),
                        "train_index": nb.get("train_index", nb.get("train_id")),
                        "true_outcome": nb.get("true_outcome"),
                    }
                )
        if matches:
            overlap_cases.append(
                {
                    "case_number": row.get("case_number", row.get("test_id")),
                    "patient_id": current_pid,
                    "encounter_id": row.get("encounter_id", row.get("hadm_id")),
                    "gold": row.get("gold"),
                    "matches": matches,
                }
            )
    return {
        "path": str(path),
        "n": total,
        "self_patient_overlap_n": len(overlap_cases),
        "self_patient_overlap_rate": len(overlap_cases) / total if total else 0.0,
        "examples": overlap_cases[:20],
    }


def main() -> None:
    result = {name: audit(path) for name, path in TASKS.items()}
    OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
