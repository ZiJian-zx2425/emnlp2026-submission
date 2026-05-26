#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import gzip
import json
import shutil
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from pathlib import Path


ROOT = Path("/path/to/project")
SRC_ROOT = ROOT / "results_all/s1_ehrshot"
OUT_ROOT = ROOT / "results_all/s1_ehrshot_admissiov3"

ADMISSIONS = Path("/path/to/workspace/mimicIV/mimiciv/1.0/core/admissions.csv.gz")
ICUSTAYS = Path("/path/to/workspace/mimicIV/mimiciv/1.0/icu/icustays.csv.gz")
TRANSFERS = Path("/path/to/workspace/mimicIV/mimiciv/1.0/core/transfers.csv.gz")

BATCHES = [
    "batch_0_19",
    "batch_20_29",
    "batch_30_39",
    "batch_40_49",
    "batch_50_59",
]
TASKS = [
    "Readmission30d",
    "MortalityNextAdmission",
    "LongLengthOfStay",
    "ICUTransfer",
]
DATASET_FILES = [
    "dataset_all.jsonl",
    "dataset_raw.jsonl",
    "dataset_train.jsonl",
    "dataset_val.jsonl",
    "dataset_test.jsonl",
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--batch", choices=BATCHES)
    p.add_argument("--task", choices=TASKS)
    p.add_argument("--array-index", type=int)
    p.add_argument("--src-root", type=Path, default=SRC_ROOT)
    p.add_argument("--out-root", type=Path, default=OUT_ROOT)
    args = p.parse_args()
    if args.array_index is not None:
        if args.batch or args.task:
            raise SystemExit("--array-index cannot be combined with --batch/--task")
        pairs = [(b, t) for b in BATCHES for t in TASKS]
        if args.array_index < 0 or args.array_index >= len(pairs):
            raise SystemExit(f"--array-index must be 0..{len(pairs) - 1}")
        args.batch, args.task = pairs[args.array_index]
    if not args.batch or not args.task:
        raise SystemExit("Provide --array-index or both --batch and --task")
    return args


def parse_dt(value) -> datetime | None:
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


def load_admissions() -> tuple[dict[int, list[dict]], dict[int, dict]]:
    by_subject: dict[int, list[dict]] = defaultdict(list)
    by_hadm: dict[int, dict] = {}
    with gzip.open(ADMISSIONS, "rt") as f:
        for row in csv.DictReader(f):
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
    for subject_id in by_subject:
        by_subject[subject_id].sort(key=lambda a: (a["admittime"] or datetime.min, a["hadm_id"]))
    return by_subject, by_hadm


def load_icu_times() -> dict[int, list[datetime]]:
    by_hadm: dict[int, list[datetime]] = defaultdict(list)
    if ICUSTAYS.exists():
        with gzip.open(ICUSTAYS, "rt") as f:
            for row in csv.DictReader(f):
                hadm = row.get("hadm_id")
                intime = parse_dt(row.get("intime"))
                if hadm and intime is not None:
                    by_hadm[int(hadm)].append(intime)
    if TRANSFERS.exists():
        with gzip.open(TRANSFERS, "rt") as f:
            for row in csv.DictReader(f):
                careunit = (row.get("careunit") or "").upper()
                hadm = row.get("hadm_id")
                intime = parse_dt(row.get("intime"))
                if hadm and intime is not None and "ICU" in careunit:
                    by_hadm[int(hadm)].append(intime)
    for hadm in by_hadm:
        by_hadm[hadm] = sorted(set(by_hadm[hadm]))
    return by_hadm


def next_admission(by_subject: dict[int, list[dict]], sid: int, hadm: int) -> dict | None:
    admissions = by_subject.get(sid, [])
    for idx, adm in enumerate(admissions):
        if adm["hadm_id"] == hadm:
            return admissions[idx + 1] if idx + 1 < len(admissions) else None
    return None


def label_row(
    task: str,
    row: dict,
    by_subject: dict[int, list[dict]],
    by_hadm: dict[int, dict],
    icu_times: dict[int, list[datetime]],
) -> tuple[int | None, str]:
    md = row.get("metadata") or {}
    try:
        sid = int(md["patient_id"])
        hadm = int(md["encounter_id"])
    except Exception:
        return None, "missing_row_identifier"

    adm = by_hadm.get(hadm)
    if adm is None:
        return None, "missing_hadm"
    admit = adm["admittime"]
    discharge = adm["dischtime"]
    if admit is None or discharge is None:
        return None, "missing_time"
    if discharge < admit:
        return None, "malformed_discharge_before_admission"

    if task == "LongLengthOfStay":
        los_days = (discharge - admit).total_seconds() / 86400.0
        if admit.date() == discharge.date() or los_days < 1.0:
            return 0, "excluded_short_stay_retained_as_0"
        return int(los_days >= 7.0), "ok"

    if task == "Readmission30d":
        nxt = next_admission(by_subject, sid, hadm)
        if nxt is None or nxt.get("admittime") is None:
            return 0, "ok_no_next"
        delta_days = (nxt["admittime"] - discharge).total_seconds() / 86400.0
        if nxt["admittime"].date() == discharge.date():
            return 0, "excluded_same_day_readmission_retained_as_0"
        return int(delta_days <= 30.0), "ok"

    if task == "MortalityNextAdmission":
        if in_hospital_death(adm):
            return 0, "excluded_current_death_retained_as_0"
        nxt = next_admission(by_subject, sid, hadm)
        if nxt is None:
            return 0, "ok_no_next"
        return int(in_hospital_death(nxt)), "ok"

    if task == "ICUTransfer":
        los_days = (discharge - admit).total_seconds() / 86400.0
        if admit.date() == discharge.date() or los_days < 1.0:
            return 0, "excluded_short_stay_retained_as_0"
        prediction_time = admit + timedelta(hours=24)
        hit = any(prediction_time <= t <= discharge for t in icu_times.get(hadm, []))
        return int(hit), "ok" if hit else "ok_no_icu_after_prediction"

    raise ValueError(task)


def rewrite_jsonl(
    src: Path,
    dst: Path,
    task: str,
    by_subject: dict[int, list[dict]],
    by_hadm: dict[int, dict],
    icu_times: dict[int, list[datetime]],
) -> dict:
    stats = Counter()
    examples = []
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    dst.parent.mkdir(parents=True, exist_ok=True)

    with src.open() as fin, tmp.open("w") as fout:
        for line_no, line in enumerate(fin, start=1):
            row = json.loads(line)
            old_label = int((row.get("labels") or {}).get(task, 0))
            new_label, status = label_row(task, row, by_subject, by_hadm, icu_times)
            stats["rows"] += 1
            stats[f"status:{status}"] += 1
            stats[f"old_label:{old_label}"] += 1
            if new_label is None:
                new_label = old_label
                stats["not_recomputed_kept_old_label"] += 1
            else:
                stats["recomputed"] += 1
            stats[f"new_label:{new_label}"] += 1
            if old_label != new_label:
                stats["label_changed"] += 1
                if len(examples) < 25:
                    md = row.get("metadata") or {}
                    examples.append(
                        {
                            "line": line_no,
                            "patient_id": md.get("patient_id"),
                            "encounter_id": md.get("encounter_id"),
                            "old_label": old_label,
                            "new_label": new_label,
                            "status": status,
                            "admission_time": md.get("admission_time"),
                            "discharge_time": md.get("discharge_time"),
                        }
                    )
            row.setdefault("labels", {})[task] = int(new_label)
            md = row.setdefault("metadata", {})
            md["admissiov3_label_source"] = "mimiciv_1_0_global_relabel"
            md["admissiov3_label_status"] = status
            md["admissiov3_old_label"] = old_label
            fout.write(json.dumps(row, separators=(",", ":")) + "\n")

    tmp.replace(dst)
    return {"file": src.name, "stats": dict(stats), "changed_examples": examples}


def write_manifest(src_dir: Path, out_dir: Path, batch: str, task: str, reports: list[dict]) -> None:
    manifest = {}
    src_manifest = src_dir / "dataset_manifest.json"
    if src_manifest.exists():
        manifest = json.loads(src_manifest.read_text())
    manifest.update(
        {
            "task": task,
            "source_dataset": str(src_dir),
            "admissiov3_output": str(out_dir),
            "admissiov3_batch": batch,
            "admissiov3_label_source": "MIMIC-IV 1.0 admissions.csv.gz plus ICU icustays/transfers where needed",
            "admissiov3_relabel_rule": (
                "Recompute labels against global same-version MIMIC tables, not only records in the current batch. "
                "Rows that admission-v2 logic would exclude are retained for direct label comparison and assigned 0 "
                "with an admissio-v3 status flag."
            ),
            "admissiov3_file_reports": reports,
        }
    )
    (out_dir / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def main() -> None:
    args = parse_args()
    src_dir = args.src_root / args.batch / args.task
    out_dir = args.out_root / args.batch / args.task
    if not src_dir.exists():
        raise SystemExit(f"Missing source directory: {src_dir}")

    print(f"[admissiov3] batch={args.batch} task={args.task}")
    print(f"[admissiov3] source={src_dir}")
    print(f"[admissiov3] output={out_dir}")
    by_subject, by_hadm = load_admissions()
    icu_times = load_icu_times() if args.task == "ICUTransfer" else {}

    reports = []
    for name in DATASET_FILES:
        src = src_dir / name
        if not src.exists():
            continue
        dst = out_dir / name
        print(f"[admissiov3] rewriting {src} -> {dst}", flush=True)
        reports.append(rewrite_jsonl(src, dst, args.task, by_subject, by_hadm, icu_times))

    aux = src_dir / "lab_code_selected_bounds.parquet"
    if aux.exists():
        shutil.copy2(aux, out_dir / aux.name)
    write_manifest(src_dir, out_dir, args.batch, args.task, reports)
    print(json.dumps({"batch": args.batch, "task": args.task, "reports": reports}, indent=2))


if __name__ == "__main__":
    main()
