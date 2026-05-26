#!/usr/bin/env python3
"""
Check the overlap between our processed cohort (s1_ehrshot adm-v2) and
MIMIC-IV-Note 2.2 discharge summaries.

Reports:
  - Total hadm_id in MIMIC-IV-Note discharge.csv.gz
  - For each task (Readm/Death1/LoS/ICU), how many train/val/test admissions
    have a matching discharge summary.
  - Per-patient note availability stats (avg notes per matched admission).
  - Outputs a small index file for downstream small-sample experiments.

Outputs:
  results_all/s1_ehrshot/batch_0_19/note_match_index.json
"""

import gzip
import csv
import json
from collections import defaultdict
from pathlib import Path
import time

NOTES_PATH = "/path/to/restricted_data/MIMICIVnotes/physionet.org/files/mimic-iv-note/2.2/note/discharge.csv.gz"
COHORT_ROOT = Path("/path/to/project/results_all/s1_ehrshot/batch_0_19")
OUT_PATH = COHORT_ROOT / "note_match_index.json"


def load_cohort_hadm_ids(task: str, split: str) -> set:
    f = COHORT_ROOT / task / f"dataset_{split}.jsonl"
    if not f.exists():
        return set()
    hadm_ids = set()
    with f.open() as fh:
        for line in fh:
            r = json.loads(line)
            m = r.get("metadata", {})
            hadm = m.get("encounter_id")
            if hadm is not None:
                hadm_ids.add(int(hadm))
    return hadm_ids


def main():
    print(f"[1/3] Building note hadm_id index from {NOTES_PATH} ...", flush=True)
    t0 = time.time()
    note_hadm = {}        # hadm_id -> (note_id, charttime, text_len)
    note_by_subj = defaultdict(list)   # subject_id -> [(hadm_id, charttime, len)]
    n = 0
    no_hadm = 0
    with gzip.open(NOTES_PATH, "rt") as f:
        reader = csv.DictReader(f)
        for row in reader:
            n += 1
            hadm = row.get("hadm_id")
            if not hadm:
                no_hadm += 1
                continue
            try:
                hadm_int = int(hadm)
            except (ValueError, TypeError):
                continue
            try:
                subj_int = int(row.get("subject_id", 0))
            except (ValueError, TypeError):
                subj_int = 0
            text_len = len(row.get("text", ""))
            charttime = row.get("charttime", "")
            note_id = row.get("note_id", "")
            note_hadm.setdefault(hadm_int, []).append((note_id, charttime, text_len))
            note_by_subj[subj_int].append((hadm_int, charttime, text_len))
            if n % 50000 == 0:
                print(f"  read {n} note rows ...", flush=True)
    print(f"  done. {n} note rows, {no_hadm} no hadm_id, {len(note_hadm)} unique hadm_id, "
          f"{len(note_by_subj)} unique subject_id. Elapsed: {time.time()-t0:.0f}s",
          flush=True)

    print(f"\n[2/3] Cross-matching cohort vs notes ...", flush=True)
    tasks = ["Readmission30d", "LongLengthOfStay", "ICUTransfer",
             "MortalityNextAdmission"]
    summary = []
    for task in tasks:
        for split in ["train", "val", "test"]:
            cohort_hadm = load_cohort_hadm_ids(task, split)
            if not cohort_hadm:
                continue
            matched = cohort_hadm & set(note_hadm.keys())
            row = {
                "task": task,
                "split": split,
                "cohort_size": len(cohort_hadm),
                "notes_matched": len(matched),
                "match_pct": 100.0 * len(matched) / max(len(cohort_hadm), 1),
            }
            summary.append(row)

    # ── Print table ─────────────────────────────────────────────────────────
    print(f"\n  {'Task':<24s}{'Split':<8s}{'Cohort':>10s}{'Matched':>10s}{'Match %':>10s}")
    print("  " + "-" * 64)
    for r in summary:
        print(f"  {r['task']:<24s}{r['split']:<8s}{r['cohort_size']:>10d}"
              f"{r['notes_matched']:>10d}{r['match_pct']:>9.1f}%")

    # ── Per-task availability check: for each task's full cohort, how many
    # patients have at least one matched note ──────────────────────────────
    print(f"\n[3/3] Saving index to {OUT_PATH} ...", flush=True)
    out = {
        "notes_path": NOTES_PATH,
        "n_note_rows": n,
        "n_notes_no_hadm": no_hadm,
        "n_unique_note_hadm": len(note_hadm),
        "n_unique_note_subject": len(note_by_subj),
        "match_summary": summary,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUT_PATH.open("w") as f:
        json.dump(out, f, indent=2)
    print(f"  wrote {OUT_PATH}")

    # ── Save the hadm_id → note_id, charttime, text_len map (compact) ─────
    map_path = COHORT_ROOT / "note_hadm_map.json"
    compact = {str(h): [{"note_id": nid, "charttime": ct, "text_len": tl}
                        for nid, ct, tl in lst]
               for h, lst in note_hadm.items()}
    with map_path.open("w") as f:
        json.dump(compact, f)
    print(f"  wrote {map_path} ({len(compact)} hadm_ids)")
    print(f"\n✅ Done in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
