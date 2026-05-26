#!/usr/bin/env python3
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path("/path/to/project/results_all/s1_ehrshot_admissionv4")
BATCHES = [
    "batch_0_19",
    "batch_20_29",
    "batch_30_39",
    "batch_40_49",
    "batch_50_59",
]
TASKS = ["Readmission30d", "MortalityNextAdmission"]
SPLITS = ["train", "val", "test"]
OUT = Path(__file__).with_name("admissionv4_patient_split_audit.json")


def iter_rows(path: Path):
    with path.open() as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def audit_task(task: str) -> dict:
    splits_by_patient: dict[int, set[str]] = defaultdict(set)
    rows_by_split: Counter[str] = Counter()
    patients_by_split: dict[str, set[int]] = {split: set() for split in SPLITS}

    for batch in BATCHES:
        for split in SPLITS:
            path = ROOT / batch / task / f"dataset_{split}.jsonl"
            if not path.exists():
                continue
            for row in iter_rows(path):
                pid = int((row.get("metadata") or {})["patient_id"])
                splits_by_patient[pid].add(split)
                patients_by_split[split].add(pid)
                rows_by_split[split] += 1

    cross_split = {
        str(pid): sorted(splits)
        for pid, splits in splits_by_patient.items()
        if len(splits) > 1
    }
    pairwise = {
        "train_val": len(patients_by_split["train"] & patients_by_split["val"]),
        "train_test": len(patients_by_split["train"] & patients_by_split["test"]),
        "val_test": len(patients_by_split["val"] & patients_by_split["test"]),
    }
    return {
        "task": task,
        "rows_by_split": dict(rows_by_split),
        "patients_by_split": {k: len(v) for k, v in patients_by_split.items()},
        "unique_patients": len(splits_by_patient),
        "pairwise_patient_intersections": pairwise,
        "cross_split_patient_count": len(cross_split),
        "cross_split_patient_examples": dict(list(cross_split.items())[:20]),
    }


def main() -> None:
    result = {
        "root": str(ROOT),
        "audit": [audit_task(task) for task in TASKS],
    }
    OUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
