#!/usr/bin/env python3
"""
Estimate patient-level mortality prevalence WITHOUT rebuilding.

For our existing patient-level cohort (the patients in s1_ehrshot_patientlevel/
Readmission30d/), compute the in-hospital mortality rate at their LAST admission
using raw MIMIC-IV admissions.csv.gz.

Also compute:
  - All-subjects mortality prevalence (last admission in-hospital death)
  - ≥2-admission subjects mortality prev
  - Compare to published MIMIC-IV / EHRSHOT / KARE numbers
"""

import gzip
import csv
import json
from collections import defaultdict
from pathlib import Path
from datetime import datetime

ADMISSIONS_PATH = "/path/to/workspace/mimicIV/mimiciv/1.0/core/admissions.csv.gz"
PATIENTLEVEL_READM = Path(
    "/path/to/project/results_all/s1_ehrshot_patientlevel/batch_0_19/Readmission30d"
)


def parse_dt(s):
    if not s or s == "" or s == "NULL":
        return None
    try:
        return datetime.fromisoformat(s)
    except Exception:
        return None


def main():
    # ── 1. Load full raw MIMIC admissions per subject ───────────────────────
    print("[1/4] Loading raw MIMIC-IV admissions.csv ...", flush=True)
    by_subj = defaultdict(list)
    with gzip.open(ADMISSIONS_PATH, "rt") as f:
        reader = csv.DictReader(f)
        for row in reader:
            sid = int(row["subject_id"])
            flag = int(row.get("hospital_expire_flag") or 0)
            admt = parse_dt(row.get("admittime"))
            deathtime = parse_dt(row.get("deathtime"))
            died = flag == 1 or deathtime is not None
            by_subj[sid].append({
                "hadm_id": int(row["hadm_id"]),
                "admittime": admt,
                "died": died,
            })
    for sid in by_subj:
        by_subj[sid].sort(key=lambda a: (a["admittime"] or datetime.min))
    print(f"  loaded {sum(len(v) for v in by_subj.values())} admissions, "
          f"{len(by_subj)} subjects", flush=True)

    # ── 2. Aggregate: ALL subjects (any # admissions) ────────────────────────
    print("\n[2/4] Across ALL MIMIC-IV subjects:", flush=True)
    n_all = len(by_subj)
    n_died_last = sum(1 for sid, lst in by_subj.items() if lst[-1]["died"])
    n_died_any = sum(1 for sid, lst in by_subj.items()
                     if any(a["died"] for a in lst))
    print(f"  subjects: {n_all}")
    print(f"  subjects who died AT LAST admission: {n_died_last} "
          f"({100*n_died_last/n_all:.2f}%) ← patient-level mortality if LAST adm")
    print(f"  subjects who died AT ANY admission: {n_died_any} "
          f"({100*n_died_any/n_all:.2f}%)")

    # ── 3. Aggregate: ≥2 admission subjects only (our patient-level cohort) ─
    print("\n[3/4] Among MIMIC-IV subjects with ≥2 admissions:", flush=True)
    subj_ge2 = [(sid, lst) for sid, lst in by_subj.items() if len(lst) >= 2]
    n_ge2 = len(subj_ge2)
    n_died_last_ge2 = sum(1 for _, lst in subj_ge2 if lst[-1]["died"])
    print(f"  ≥2-admission subjects: {n_ge2}")
    print(f"  died at LAST admission: {n_died_last_ge2} "
          f"({100*n_died_last_ge2/n_ge2:.2f}%) ← if we used ALL ≥2-adm subjects")

    # ── 4. Aggregate: only subjects IN our patient-level cohort ──────────────
    print("\n[4/4] Among subjects in OUR s1_ehrshot_patientlevel/Readm30d cohort:",
          flush=True)
    for split in ["train", "val", "test"]:
        f = PATIENTLEVEL_READM / f"dataset_{split}.jsonl"
        if not f.exists():
            print(f"  {split}: file missing")
            continue
        cohort_subjects = set()
        with f.open() as fh:
            for line in fh:
                r = json.loads(line)
                cohort_subjects.add(int(r["metadata"]["patient_id"]))
        n_in_cohort = len(cohort_subjects)
        # For each cohort subject, look up raw MIMIC and check last admission death
        died_last_in_cohort = 0
        not_found = 0
        for sid in cohort_subjects:
            lst = by_subj.get(sid, [])
            if not lst:
                not_found += 1
                continue
            if lst[-1]["died"]:
                died_last_in_cohort += 1
        prev = 100 * died_last_in_cohort / max(n_in_cohort - not_found, 1)
        print(f"  {split}: cohort={n_in_cohort}, not_found_in_MIMIC={not_found}, "
              f"died_at_last={died_last_in_cohort}, prev={prev:.2f}%")

    # ── 5. Comparison to published numbers ──────────────────────────────────
    print("\n" + "=" * 70)
    print("COMPARISON TO PUBLISHED NUMBERS")
    print("=" * 70)
    print("""
  EHRSHOT-aligned 30-day mortality (Stanford STARR, Wornow NeurIPS 2023):
    Stanford STARR test prev ~5%

  KARE mortality (Jiang ICLR 2025, MIMIC-IV):
    Balanced 5K+5K (artificial 50% test prev)
    Natural prev not reported

  EMERGE mortality (Zhu KDD 2024, MIMIC-III):
    Natural prev ~13% (next-visit mortality among patients with ≥2 visits)

  Standard MIMIC-IV in-hospital mortality (any single ICU admission):
    ICU-only: ~10-15%
    All admissions: ~2-5%

  Patient-level mortality at LAST admission (≥2 visits):
    Typically 5-15% depending on cohort selection
""")


if __name__ == "__main__":
    main()
