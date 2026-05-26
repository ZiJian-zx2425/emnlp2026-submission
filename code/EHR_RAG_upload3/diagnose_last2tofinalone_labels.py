#!/usr/bin/env python3
from __future__ import annotations

import csv
import json
from collections import Counter
from datetime import datetime
from pathlib import Path


ROOT = Path("/path/to/project")
DATASET_ROOT = ROOT / "results_all/EMNLP2026_final_dataset_admissionv2_last2tofinalone"
MIMIC_ADMISSIONS = Path("/path/to/workspace/mimicIV/mimiciv/1.0/core/admissions.csv.gz")


def parse_dt(text):
    if text is None:
        return None
    text = str(text).strip()
    if not text:
        return None
    try:
        return datetime.fromisoformat(text)
    except ValueError:
        return None


def load_admission_death_map() -> dict[int, int]:
    import gzip

    death_by_hadm: dict[int, int] = {}
    with gzip.open(MIMIC_ADMISSIONS, "rt", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            hadm = row.get("hadm_id")
            if not hadm:
                continue
            death_by_hadm[int(hadm)] = int(
                str(row.get("hospital_expire_flag") or "0") == "1"
                or bool(str(row.get("deathtime") or "").strip())
            )
    return death_by_hadm


def diagnose_task(task: str, death_by_hadm: dict[int, int] | None = None) -> dict:
    path = DATASET_ROOT / task / "dataset_all.jsonl"
    counts = Counter()
    split_counts = Counter()
    bad_time = 0
    patient_ids = set()
    examples_positive = []
    mismatches = []

    with path.open("r", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            meta = rec["metadata"]
            y = int(rec["labels"][task])
            counts[y] += 1
            split_counts[str(meta.get("split"))] += 1
            patient_ids.add(int(meta["patient_id"]))
            last2_admit = parse_dt(meta.get("last2_admission_time"))
            final_admit = parse_dt(meta.get("final_admission_time"))
            if last2_admit is None or final_admit is None or final_admit < last2_admit:
                bad_time += 1
            if y == 1 and len(examples_positive) < 20:
                examples_positive.append(
                    {
                        "patient_id": meta["patient_id"],
                        "last2_encounter_id": meta["last2_encounter_id"],
                        "final_encounter_id": meta["final_encounter_id"],
                        "last2_discharge_time": meta.get("last2_discharge_time"),
                        "final_admission_time": meta.get("final_admission_time"),
                        "label": y,
                    }
                )
            if task == "MortalityNextAdmission" and death_by_hadm is not None:
                final_id = int(meta["final_encounter_id"])
                direct = death_by_hadm.get(final_id)
                if direct is None or direct != y:
                    if len(mismatches) < 50:
                        mismatches.append(
                            {
                                "patient_id": meta["patient_id"],
                                "last2_encounter_id": meta["last2_encounter_id"],
                                "final_encounter_id": final_id,
                                "dataset_label": y,
                                "mimic_direct_death": direct,
                            }
                        )
            elif task == "Readmission30d":
                last2_discharge = parse_dt(meta.get("last2_discharge_time"))
                if last2_discharge is not None and final_admit is not None:
                    delta = (final_admit - last2_discharge).total_seconds() / 86400.0
                    direct = int(delta >= 0 and final_admit.date() != last2_discharge.date() and delta <= 30)
                    if direct != y and len(mismatches) < 50:
                        mismatches.append(
                            {
                                "patient_id": meta["patient_id"],
                                "last2_encounter_id": meta["last2_encounter_id"],
                                "final_encounter_id": meta["final_encounter_id"],
                                "dataset_label": y,
                                "direct_readmission30d": direct,
                                "delta_days": delta,
                            }
                        )

    return {
        "task": task,
        "n_rows": sum(counts.values()),
        "n_unique_patients": len(patient_ids),
        "label_counts": dict(counts),
        "split_counts": dict(split_counts),
        "bad_time_order_rows": bad_time,
        "first_positive_examples": examples_positive,
        "n_mismatches_first50_cap": len(mismatches),
        "mismatch_examples": mismatches,
    }


def main() -> None:
    death_by_hadm = load_admission_death_map()
    out = {
        "mimic_admissions_path": str(MIMIC_ADMISSIONS),
        "mimic_total_admissions": len(death_by_hadm),
        "mimic_hospital_death_admissions": sum(death_by_hadm.values()),
        "tasks": [
            diagnose_task("Readmission30d"),
            diagnose_task("MortalityNextAdmission", death_by_hadm),
        ],
    }
    out_path = DATASET_ROOT / "label_diagnostic_report.json"
    out_path.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
