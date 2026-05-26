#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import gzip
import json
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any


ROOT = Path("/path/to/project")
DEFAULT_DATASET_ROOT = ROOT / "results_all/EMNLP2026_final_dataset_admissionv2_last2tofinalone"
DEFAULT_ADMISSIONS = Path("/path/to/workspace/mimicIV/mimiciv/1.0/core/admissions.csv.gz")


def parse_dt(value: Any) -> datetime | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        return datetime.fromisoformat(text)
    except ValueError:
        return None


def load_mimic_last2(admissions_path: Path) -> dict[int, dict[str, Any]]:
    by_patient: dict[int, list[dict[str, Any]]] = defaultdict(list)
    with gzip.open(admissions_path, "rt", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                sid = int(row["subject_id"])
                hadm = int(row["hadm_id"])
            except Exception:
                continue
            admit = parse_dt(row.get("admittime"))
            discharge = parse_dt(row.get("dischtime"))
            if admit is None:
                continue
            by_patient[sid].append(
                {
                    "hadm_id": hadm,
                    "admittime": admit,
                    "dischtime": discharge,
                    "hospital_expire_flag": int(row.get("hospital_expire_flag") or 0),
                    "deathtime": parse_dt(row.get("deathtime")),
                }
            )

    out: dict[int, dict[str, Any]] = {}
    for sid, admissions in by_patient.items():
        ordered = sorted(admissions, key=lambda r: (r["admittime"], r["hadm_id"]))
        if len(ordered) < 2:
            continue
        last2 = ordered[-2]
        final = ordered[-1]
        out[sid] = {
            "n_mimic_admissions": len(ordered),
            "mimic_last2_hadm_id": last2["hadm_id"],
            "mimic_final_hadm_id": final["hadm_id"],
            "mimic_last2_admittime": last2["admittime"].isoformat(sep=" "),
            "mimic_final_admittime": final["admittime"].isoformat(sep=" "),
            "mimic_last2_dischtime": last2["dischtime"].isoformat(sep=" ") if last2["dischtime"] else None,
            "mimic_final_dischtime": final["dischtime"].isoformat(sep=" ") if final["dischtime"] else None,
            "mimic_final_hospital_death": int(
                final["hospital_expire_flag"] == 1 or final["deathtime"] is not None
            ),
        }
    return out


def check_task(dataset_root: Path, task: str, mimic_last2: dict[int, dict[str, Any]]) -> dict[str, Any]:
    path = dataset_root / task / "dataset_all.jsonl"
    counts = Counter()
    label_counts = Counter()
    examples = []
    mismatch_types = Counter()

    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            counts["rows"] += 1
            rec = json.loads(line)
            meta = rec.get("metadata") or {}
            labels = rec.get("labels") or {}
            try:
                sid = int(meta["patient_id"])
                ds_last2 = int(meta["last2_encounter_id"])
                ds_final = int(meta["final_encounter_id"])
            except Exception:
                counts["bad_metadata"] += 1
                continue
            label_counts[str(labels.get(task))] += 1
            truth = mimic_last2.get(sid)
            if truth is None:
                counts["patient_not_in_mimic_or_lt2"] += 1
                continue
            true_last2 = int(truth["mimic_last2_hadm_id"])
            true_final = int(truth["mimic_final_hadm_id"])
            ok_last2 = ds_last2 == true_last2
            ok_final = ds_final == true_final
            if ok_last2 and ok_final:
                counts["match_both"] += 1
            else:
                counts["mismatch"] += 1
                if not ok_last2 and not ok_final:
                    mismatch_types["both"] += 1
                elif not ok_last2:
                    mismatch_types["last2_only"] += 1
                else:
                    mismatch_types["final_only"] += 1
                if len(examples) < 50:
                    examples.append(
                        {
                            "patient_id": sid,
                            "dataset_last2_hadm_id": ds_last2,
                            "dataset_final_hadm_id": ds_final,
                            "mimic_last2_hadm_id": true_last2,
                            "mimic_final_hadm_id": true_final,
                            "dataset_last2_admission_time": meta.get("last2_admission_time"),
                            "dataset_final_admission_time": meta.get("final_admission_time"),
                            **truth,
                            "label": labels.get(task),
                        }
                    )

    rows = counts["rows"]
    return {
        "task": task,
        "dataset_path": str(path),
        "counts": dict(counts),
        "label_counts": dict(label_counts),
        "mismatch_types": dict(mismatch_types),
        "match_rate_both": counts["match_both"] / rows if rows else None,
        "mismatch_examples_first50": examples,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    p.add_argument("--admissions-path", type=Path, default=DEFAULT_ADMISSIONS)
    p.add_argument("--tasks", nargs="+", default=["Readmission30d", "MortalityNextAdmission"])
    p.add_argument("--out", type=Path, default=DEFAULT_DATASET_ROOT / "mimic_last2_admission_check.json")
    args = p.parse_args()

    mimic_last2 = load_mimic_last2(args.admissions_path)
    report = {
        "admissions_path": str(args.admissions_path),
        "dataset_root": str(args.dataset_root),
        "n_mimic_patients_with_ge2_admissions": len(mimic_last2),
        "tasks": [check_task(args.dataset_root, task, mimic_last2) for task in args.tasks],
    }
    args.out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
