#!/usr/bin/env python3
from __future__ import annotations

import csv
import gzip
import json
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path


ROOT = Path("/path/to/project")
DATA_ROOT = ROOT / "results_all/s1_ehrshot_admissionv4"
MIMIC_ROOT = Path("/path/to/workspace/mimicIV/mimiciv/2.2")
OUT_DIR = ROOT / "paper/research/analyses/admissionv4_mortality_postdischarge_label_audit"
TASK = "MortalityNextAdmission"
BATCHES = ["batch_0_19", "batch_20_29", "batch_30_39", "batch_40_49", "batch_50_59"]
SPLITS = ["train", "val", "test", "all"]
WINDOWS = [30, 60, 90]


def parse_dt(value: str | None) -> datetime | None:
    if not value:
        return None
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d"):
        try:
            return datetime.strptime(value, fmt)
        except ValueError:
            pass
    raise ValueError(value)


def is_hospice(value: str | None) -> bool:
    return "HOSPICE" in (value or "").upper()


def is_died_location(value: str | None) -> bool:
    return (value or "").upper().strip() == "DIED"


def iter_rows(split: str):
    for batch in BATCHES:
        path = DATA_ROOT / batch / TASK / f"dataset_{split}.jsonl"
        with path.open() as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                md = row["metadata"]
                yield {
                    "batch": batch,
                    "split": split,
                    "subject_id": int(md["patient_id"]),
                    "hadm_id": int(md["encounter_id"]),
                    "current_label": int(row["labels"][TASK]),
                }


def load_needed_ids() -> tuple[list[dict], set[int], set[int]]:
    rows = []
    subjects: set[int] = set()
    hadms: set[int] = set()
    for split in SPLITS:
        for row in iter_rows(split):
            rows.append(row)
            subjects.add(row["subject_id"])
            hadms.add(row["hadm_id"])
    return rows, subjects, hadms


def load_patients(subjects: set[int]) -> dict[int, datetime | None]:
    out = {}
    with gzip.open(MIMIC_ROOT / "hosp/patients.csv.gz", "rt", newline="") as f:
        for row in csv.DictReader(f):
            sid = int(row["subject_id"])
            if sid in subjects:
                out[sid] = parse_dt(row.get("dod") or None)
    return out


def load_admissions(hadms: set[int]) -> dict[int, dict[str, str]]:
    out = {}
    with gzip.open(MIMIC_ROOT / "hosp/admissions.csv.gz", "rt", newline="") as f:
        for row in csv.DictReader(f):
            hid = int(row["hadm_id"])
            if hid in hadms:
                out[hid] = row
    return out


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows, subjects, hadms = load_needed_ids()
    patients = load_patients(subjects)
    admissions = load_admissions(hadms)
    if len(patients) != len(subjects):
        raise RuntimeError(f"matched patients {len(patients)} != needed {len(subjects)}")
    if len(admissions) != len(hadms):
        raise RuntimeError(f"matched admissions {len(admissions)} != needed {len(hadms)}")

    stats: dict[str, Counter] = defaultdict(Counter)
    by_batch_split: dict[str, Counter] = defaultdict(Counter)
    examples: dict[int, list[dict]] = {w: [] for w in WINDOWS}

    for row in rows:
        split = row["split"]
        batch_split = f"{row['batch']}:{split}"
        adm = admissions[row["hadm_id"]]
        dod = patients[row["subject_id"]]
        dis = parse_dt(adm.get("dischtime") or None)
        dea = parse_dt(adm.get("deathtime") or None)
        discharge_location = adm.get("discharge_location") or ""
        excluded = (
            is_hospice(discharge_location)
            or dea is not None
            or str(adm.get("hospital_expire_flag", "")).strip() == "1"
            or is_died_location(discharge_location)
        )
        days = None
        if dod is not None and dis is not None:
            days = (dod.date() - dis.date()).days

        for key in (split, "all_splits"):
            stats[key]["n"] += 1
            stats[key]["current_pos"] += row["current_label"]
            if excluded:
                stats[key]["excluded"] += 1
            else:
                stats[key]["eligible"] += 1
                for window in WINDOWS:
                    label = int(days is not None and 0 <= days <= window)
                    stats[key][f"pos_{window}d"] += label
                    if label and len(examples[window]) < 10:
                        examples[window].append(
                            {
                                "split": split,
                                "batch": row["batch"],
                                "subject_id": row["subject_id"],
                                "hadm_id": row["hadm_id"],
                                "dischtime": adm.get("dischtime") or None,
                                "dod": dod.strftime("%Y-%m-%d") if dod else None,
                                "days_after_discharge": days,
                                "discharge_location": discharge_location,
                            }
                        )
        by_batch_split[batch_split]["n"] += 1
        if excluded:
            by_batch_split[batch_split]["excluded"] += 1
        else:
            by_batch_split[batch_split]["eligible"] += 1
            for window in WINDOWS:
                by_batch_split[batch_split][f"pos_{window}d"] += int(days is not None and 0 <= days <= window)

    def render(counter: Counter) -> dict:
        eligible = max(counter["eligible"], 1)
        out = {k: int(v) for k, v in counter.items()}
        out["current_prev_all_rows"] = counter["current_pos"] / max(counter["n"], 1)
        for window in WINDOWS:
            out[f"prev_{window}d_eligible"] = counter[f"pos_{window}d"] / eligible
        return out

    summary = {
        "task": TASK,
        "definition": "strict post-discharge mortality using MIMIC-IV v2.2 dod; excludes hospice, deathtime, hospital_expire_flag=1, discharge_location=DIED",
        "windows_days": WINDOWS,
        "by_split": {k: render(stats[k]) for k in ["train", "val", "test", "all", "all_splits"]},
        "by_batch_split": {k: render(v) for k, v in sorted(by_batch_split.items())},
        "examples": examples,
    }
    out = OUT_DIR / "postdischarge_mortality_window_popularity_30_60_90.json"
    out.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary["by_split"], indent=2), flush=True)
    print(f"[done] wrote {out}", flush=True)


if __name__ == "__main__":
    main()
