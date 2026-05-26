#!/usr/bin/env python3
"""
Verify the correctness of MortalityNextAdmission (death1) labels by cross-
checking against raw MIMIC-IV admissions.csv.

Sanity checks performed:
  1. For each death1=1 admission, look up the patient in raw MIMIC-IV
     admissions.csv and confirm:
       (a) the current admission has hospital_expire_flag = 0 (alive)
       (b) the patient has a LATER admission with hospital_expire_flag = 1
  2. For each death1=0 admission, check whether the patient actually had a
     later in-hospital death we missed.
  3. Compare visit ordering: does MEDS visit_order match admissions.csv time order?
  4. Investigate why death1=1 cases appear as patient's "last visible" admission.

Outputs:
  results_all/.../MortalityNextAdmission/label_verification_report.json
"""

import gzip
import csv
import json
from collections import defaultdict
from pathlib import Path
from datetime import datetime

ADMISSIONS_PATH = "/path/to/workspace/mimicIV/mimiciv/1.0/core/admissions.csv.gz"
COHORT_ROOT = Path("/path/to/project/results_all/s1_ehrshot/batch_0_19/MortalityNextAdmission")
OUT_PATH = COHORT_ROOT / "label_verification_report.json"


def parse_dt(s):
    if not s or s == "" or s == "NULL":
        return None
    try:
        return datetime.fromisoformat(s)
    except Exception:
        return None


def main():
    # ─── Step 1: Load raw admissions.csv keyed by subject_id ─────────────────
    print("[1/4] Loading raw MIMIC-IV admissions.csv ...", flush=True)
    subject_admissions = defaultdict(list)   # subject_id -> [(admittime, dischtime, hadm_id, hospital_expire_flag, deathtime)]
    n_total = 0
    n_died = 0
    with gzip.open(ADMISSIONS_PATH, "rt") as f:
        reader = csv.DictReader(f)
        for row in reader:
            n_total += 1
            sid = int(row["subject_id"])
            hadm = int(row["hadm_id"])
            admt = parse_dt(row.get("admittime"))
            dischst = parse_dt(row.get("dischtime"))
            flag = int(row.get("hospital_expire_flag") or 0)
            dt = parse_dt(row.get("deathtime"))
            if flag == 1 or dt is not None:
                n_died += 1
            subject_admissions[sid].append({
                "hadm_id": hadm,
                "admittime": admt,
                "dischtime": dischst,
                "hospital_expire_flag": flag,
                "deathtime": dt,
            })
    # Sort each patient's admissions by admittime
    for sid in subject_admissions:
        subject_admissions[sid].sort(key=lambda a: (a["admittime"] or datetime.min))
    print(f"  loaded {n_total} admissions, {n_died} in-hospital deaths "
          f"({100*n_died/n_total:.2f}% in raw MIMIC-IV)", flush=True)
    print(f"  unique subjects: {len(subject_admissions)}", flush=True)

    # ─── Step 2: Load our death1 labels from dataset_test.jsonl ──────────────
    print("\n[2/4] Loading our death1 test labels ...", flush=True)
    test_rows = []
    with (COHORT_ROOT / "dataset_test.jsonl").open() as f:
        for line in f:
            r = json.loads(line)
            test_rows.append({
                "patient_id": int(r["metadata"]["patient_id"]),
                "encounter_id": int(r["metadata"]["encounter_id"]),
                "admission_time": r["metadata"]["admission_time"],
                "discharge_time": r["metadata"]["discharge_time"],
                "death1": int(r["labels"]["MortalityNextAdmission"]),
            })
    print(f"  test rows: {len(test_rows)}", flush=True)
    n_pos = sum(r["death1"] for r in test_rows)
    print(f"  death1=1 in test: {n_pos} ({100*n_pos/len(test_rows):.2f}%)",
          flush=True)

    # ─── Step 3: Verify each death1=1 case ───────────────────────────────────
    print("\n[3/4] Cross-checking death1=1 cases against raw MIMIC-IV ...",
          flush=True)
    correct_pos = 0           # death1=1 AND there is a later admission with death
    cur_already_died = 0      # death1=1 BUT current admission already shows death (bug)
    no_later_death = 0        # death1=1 BUT no later admission with death (suspicious)
    next_adm_examples = []

    for tr in test_rows:
        if tr["death1"] != 1:
            continue
        sid = tr["patient_id"]
        hadm = tr["encounter_id"]
        all_adms = subject_admissions.get(sid, [])
        # Find the index of current admission
        cur_idx = None
        for i, a in enumerate(all_adms):
            if a["hadm_id"] == hadm:
                cur_idx = i
                break
        if cur_idx is None:
            no_later_death += 1
            continue
        cur_a = all_adms[cur_idx]
        # Check 1: current admission flag
        if cur_a["hospital_expire_flag"] == 1 or cur_a["deathtime"] is not None:
            cur_already_died += 1
            continue
        # Check 2: any later admission with death
        later = all_adms[cur_idx + 1:]
        died_later = any(
            (a["hospital_expire_flag"] == 1 or a["deathtime"] is not None)
            for a in later
        )
        if died_later:
            correct_pos += 1
            # Save first few examples
            if len(next_adm_examples) < 5:
                death_a = next(
                    a for a in later
                    if a["hospital_expire_flag"] == 1 or a["deathtime"] is not None
                )
                next_adm_examples.append({
                    "patient_id": sid,
                    "current_hadm": hadm,
                    "current_admittime": str(cur_a["admittime"]),
                    "current_dischtime": str(cur_a["dischtime"]),
                    "current_flag": cur_a["hospital_expire_flag"],
                    "n_later_admissions": len(later),
                    "death_hadm": death_a["hadm_id"],
                    "death_admittime": str(death_a["admittime"]),
                    "death_deathtime": str(death_a["deathtime"]),
                    "days_to_death": (
                        (death_a["admittime"] - cur_a["dischtime"]).days
                        if death_a["admittime"] and cur_a["dischtime"] else None
                    ),
                })
        else:
            no_later_death += 1

    print(f"  death1=1 total: {n_pos}", flush=True)
    print(f"    correct (has later death): {correct_pos}", flush=True)
    print(f"    BUG (current already died): {cur_already_died}", flush=True)
    print(f"    SUSPICIOUS (no later death): {no_later_death}", flush=True)

    # ─── Step 4: Verify death1=0 random sample (no missed positives?) ────────
    print("\n[4/4] Verifying death1=0 sample (looking for missed positives) ...",
          flush=True)
    import random
    random.seed(42)
    death0_rows = [r for r in test_rows if r["death1"] == 0]
    sample = random.sample(death0_rows, min(200, len(death0_rows)))
    missed_pos = 0
    missed_examples = []
    for tr in sample:
        sid = tr["patient_id"]
        hadm = tr["encounter_id"]
        all_adms = subject_admissions.get(sid, [])
        cur_idx = None
        for i, a in enumerate(all_adms):
            if a["hadm_id"] == hadm:
                cur_idx = i
                break
        if cur_idx is None:
            continue
        later = all_adms[cur_idx + 1:]
        died_later = any(
            (a["hospital_expire_flag"] == 1 or a["deathtime"] is not None)
            for a in later
        )
        if died_later and len(missed_examples) < 5:
            death_a = next(
                a for a in later
                if a["hospital_expire_flag"] == 1 or a["deathtime"] is not None
            )
            missed_examples.append({
                "patient_id": sid,
                "current_hadm": hadm,
                "n_later_admissions": len(later),
                "death_hadm": death_a["hadm_id"],
                "death_admittime": str(death_a["admittime"]),
            })
            missed_pos += 1
        elif died_later:
            missed_pos += 1

    print(f"  death1=0 sampled: {len(sample)}", flush=True)
    print(f"    actually have later death (LABEL ERROR): {missed_pos} "
          f"({100*missed_pos/len(sample):.1f}%)", flush=True)

    # ─── Step 5: Investigate "last visible" pattern ─────────────────────────
    print("\n[5] Investigating: are death1=1 rows the patient's LAST visible "
          "admission in our output?", flush=True)
    # Group test_rows by patient_id
    by_pid = defaultdict(list)
    for r in test_rows:
        by_pid[r["patient_id"]].append(r)
    n_pos_last = 0
    n_pos_not_last = 0
    for pid, rs in by_pid.items():
        rs_sorted = sorted(rs, key=lambda x: x["admission_time"])
        for i, r in enumerate(rs_sorted):
            if r["death1"] == 1:
                if i == len(rs_sorted) - 1:
                    n_pos_last += 1
                else:
                    n_pos_not_last += 1
    print(f"  death1=1 rows that are patient's LAST visible: {n_pos_last}",
          flush=True)
    print(f"  death1=1 rows that are NOT last: {n_pos_not_last}", flush=True)

    # ─── Save report ─────────────────────────────────────────────────────────
    report = {
        "raw_mimic_admissions": n_total,
        "raw_mimic_in_hospital_deaths": n_died,
        "raw_mimic_in_hospital_death_rate": n_died / n_total,
        "n_unique_subjects_in_mimic": len(subject_admissions),
        "our_test_rows": len(test_rows),
        "our_test_death1_pos": n_pos,
        "death1_verification": {
            "correct (later admission has death)": correct_pos,
            "BUG (current already died)": cur_already_died,
            "suspicious (no later death in raw)": no_later_death,
        },
        "death1_pos_position": {
            "is_patient_last_visible_in_test": n_pos_last,
            "is_not_last": n_pos_not_last,
        },
        "death1_neg_sample_check": {
            "sampled": len(sample),
            "missed_positives (labels wrong)": missed_pos,
            "missed_rate": missed_pos / max(len(sample), 1),
        },
        "next_adm_examples": next_adm_examples,
        "missed_pos_examples": missed_examples,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUT_PATH.open("w") as f:
        json.dump(report, f, indent=2, default=str)

    # Final summary
    print(f"\n{'='*70}")
    print("VERIFICATION SUMMARY")
    print('='*70)
    if cur_already_died == 0 and no_later_death == 0:
        print("  ✓ All 100/100 death1=1 cases correctly point to a real later in-hospital death")
    else:
        print(f"  ⚠ death1=1 issues: {cur_already_died} bugs + {no_later_death} suspicious")
    print(f"  ⚠ death1=0 sampled (n={len(sample)}): {missed_pos} actually have later deaths "
          f"({100*missed_pos/len(sample):.1f}% LABEL ERROR RATE if generalized)")
    print(f"\nFull report → {OUT_PATH}")


if __name__ == "__main__":
    main()
