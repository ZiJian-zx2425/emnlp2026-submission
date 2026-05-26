#!/usr/bin/env python3
from __future__ import annotations

import csv
import gzip
import json
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from pathlib import Path


ROOT = next(
    p
    for p in [
        Path("/path/to/project"),
        Path("/path/to/project"),
    ]
    if p.exists()
)
DATA_ROOT = ROOT / "results_all/s1_ehrshot"
ADMISSIONS = next(
    p
    for p in [
        Path("/path/to/workspace/mimicIV/mimiciv/1.0/core/admissions.csv.gz"),
        Path("/path/to/workspace/mimicIV/mimiciv/1.0/core/admissions.csv.gz"),
    ]
    if p.exists()
)
OUT = ROOT / "paper/research/analyses/admissionv2_label_audit"

TASKS = [
    "Readmission30d",
    "MortalityNextAdmission",
    "LongLengthOfStay",
    "ICUTransfer",
]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--tasks", nargs="+", default=TASKS, choices=TASKS)
    p.add_argument("--out-dir", type=Path, default=OUT)
    return p.parse_args()


def parse_dt(value):
    if value is None:
        return None
    if isinstance(value, datetime):
        return value
    text = str(value).strip()
    if not text or text == "NULL":
        return None
    return datetime.fromisoformat(text.replace("Z", "+00:00"))


def in_hospital_death(adm: dict) -> bool:
    return int(adm.get("hospital_expire_flag") or 0) == 1 or adm.get("deathtime") is not None


def load_admissions():
    by_subject = defaultdict(list)
    by_hadm = {}
    with gzip.open(ADMISSIONS, "rt") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rec = {
                "subject_id": int(row["subject_id"]),
                "hadm_id": int(row["hadm_id"]),
                "admittime": parse_dt(row.get("admittime")),
                "dischtime": parse_dt(row.get("dischtime")),
                "hospital_expire_flag": int(row.get("hospital_expire_flag") or 0),
                "deathtime": parse_dt(row.get("deathtime")),
            }
            by_subject[rec["subject_id"]].append(rec)
            by_hadm[rec["hadm_id"]] = rec
    for sid in by_subject:
        by_subject[sid].sort(key=lambda a: (a["admittime"] or datetime.min, a["hadm_id"]))
    return by_subject, by_hadm


def next_admission(by_subject, sid: int, hadm: int):
    adms = by_subject.get(sid, [])
    for i, adm in enumerate(adms):
        if adm["hadm_id"] == hadm:
            return adms[i + 1] if i + 1 < len(adms) else None
    return None


def expected_label(task: str, row: dict, by_subject, by_hadm):
    md = row["metadata"]
    sid = int(md["patient_id"])
    hadm = int(md["encounter_id"])
    adm = by_hadm.get(hadm)
    if adm is None:
        return None, "missing_hadm"
    admit = adm["admittime"]
    discharge = adm["dischtime"]
    if admit is None or discharge is None:
        return None, "missing_time"

    if task == "LongLengthOfStay":
        los_days = (discharge - admit).total_seconds() / 86400.0
        if admit.date() == discharge.date() or los_days < 1.0:
            return None, "excluded_short_stay"
        return int(los_days >= 7.0), "ok"

    if task == "Readmission30d":
        nxt = next_admission(by_subject, sid, hadm)
        if nxt is None or nxt.get("admittime") is None:
            return 0, "ok_no_next"
        delta = (nxt["admittime"] - discharge).total_seconds() / 86400.0
        if nxt["admittime"].date() == discharge.date():
            return None, "excluded_same_day_readmission"
        if delta < 0:
            return int(delta <= 30), "ok_by_builder_negative_delta"
        return int(delta <= 30), "ok"

    if task == "MortalityNextAdmission":
        if in_hospital_death(adm):
            return None, "excluded_current_death"
        nxt = next_admission(by_subject, sid, hadm)
        if nxt is None:
            return 0, "ok_no_next"
        return int(in_hospital_death(nxt)), "ok"

    if task == "ICUTransfer":
        # Exact ICU labels require MEDS raw transfer/unit events. Here we audit
        # the admission-v2 cohort and time-window contract that is derivable
        # from MIMIC admissions.csv and row metadata.
        los_days = (discharge - admit).total_seconds() / 86400.0
        if admit.date() == discharge.date() or los_days < 1.0:
            return None, "excluded_short_stay"
        return None, "icu_event_label_not_recomputed"

    raise ValueError(task)


def iter_task_rows(task: str):
    for batch in ["batch_0_19", "batch_20_29", "batch_30_39", "batch_40_49", "batch_50_59"]:
        task_dir = DATA_ROOT / batch / task
        for split in ["train", "val", "test"]:
            path = task_dir / f"dataset_{split}.jsonl"
            if not path.exists():
                continue
            with path.open() as f:
                for line_no, line in enumerate(f, start=1):
                    row = json.loads(line)
                    yield batch, split, line_no, row


def audit_task(task: str, by_subject, by_hadm):
    stats = Counter()
    examples = []
    pred_time_errors = []
    positives = Counter()
    counts = Counter()
    for batch, split, line_no, row in iter_task_rows(task):
        stats["rows"] += 1
        counts[(batch, split)] += 1
        label = int(row["labels"][task])
        positives[(batch, split)] += label
        expected, status = expected_label(task, row, by_subject, by_hadm)
        stats[f"status:{status}"] += 1

        md = row["metadata"]
        admit = parse_dt(md.get("admission_time"))
        discharge = parse_dt(md.get("discharge_time"))
        pred = parse_dt(md.get("prediction_time"))
        if admit is not None and discharge is not None and pred is not None:
            want_pred = discharge.replace(hour=23, minute=59, second=0, microsecond=0)
            if task in ("LongLengthOfStay", "ICUTransfer"):
                want_pred = admit + timedelta(hours=24)
            if pred != want_pred and len(pred_time_errors) < 20:
                pred_time_errors.append(
                    {
                        "batch": batch,
                        "split": split,
                        "line": line_no,
                        "patient_id": md.get("patient_id"),
                        "encounter_id": md.get("encounter_id"),
                        "prediction_time": str(pred),
                        "expected_prediction_time": str(want_pred),
                    }
                )
            if pred != want_pred:
                stats["prediction_time_mismatch"] += 1

        if expected is not None:
            if label == expected:
                stats["label_match"] += 1
            else:
                stats["label_mismatch"] += 1
                if len(examples) < 20:
                    examples.append(
                        {
                            "batch": batch,
                            "split": split,
                            "line": line_no,
                            "patient_id": md.get("patient_id"),
                            "encounter_id": md.get("encounter_id"),
                            "label": label,
                            "expected": expected,
                            "status": status,
                            "admission_time": md.get("admission_time"),
                            "discharge_time": md.get("discharge_time"),
                        }
                    )
        elif status.startswith("excluded_"):
            stats["excluded_row_present"] += 1
            if len(examples) < 20:
                examples.append(
                    {
                        "batch": batch,
                        "split": split,
                        "line": line_no,
                        "patient_id": md.get("patient_id"),
                        "encounter_id": md.get("encounter_id"),
                        "label": label,
                        "expected": None,
                        "status": status,
                    }
                )

    prevalence = {
        f"{batch}/{split}": {
            "n": n,
            "positive": positives[(batch, split)],
            "prevalence": positives[(batch, split)] / n if n else None,
        }
        for (batch, split), n in sorted(counts.items())
    }
    return {
        "task": task,
        "stats": dict(stats),
        "prevalence_by_batch_split": prevalence,
        "mismatch_examples": examples,
        "prediction_time_error_examples": pred_time_errors,
        "note": (
            "ICUTransfer label itself was not recomputed here because exact audit requires "
            "MEDS raw ICU/unit events; this audit verifies cohort eligibility and prediction_time."
            if task == "ICUTransfer"
            else None
        ),
    }


def main():
    args = parse_args()
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    by_subject, by_hadm = load_admissions()
    reports = {}
    for task in args.tasks:
        reports[task] = audit_task(task, by_subject, by_hadm)
        with (out_dir / f"{task}.audit.json").open("w") as f:
            json.dump(reports[task], f, indent=2)
    suffix = "four_task" if set(args.tasks) == set(TASKS) else "_".join(args.tasks)
    with (out_dir / f"admissionv2_{suffix}_label_audit.json").open("w") as f:
        json.dump(reports, f, indent=2)
    print(json.dumps({t: reports[t]["stats"] for t in args.tasks}, indent=2))
    print(f"Wrote {out_dir}")


if __name__ == "__main__":
    main()
