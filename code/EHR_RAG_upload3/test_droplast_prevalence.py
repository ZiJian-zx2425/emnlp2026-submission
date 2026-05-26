#!/usr/bin/env python3
"""
Test different cohort filtering strategies for MortalityNextAdmission task
WITHOUT rebuilding the dataset. Computes prevalence under each strategy.

Strategies tested:
  S0. Current (no filter): all admissions
  S1. KARE-style: drop right-censored alive last visit per patient
      (last visit with death1=0 is dropped; last visit with death1=1 kept)
  S2. Require ≥2 admissions per patient (drop singletons)
  S3. Combine S1 + S2

Outputs to: <task_root>/droplast_prevalence_report.json
"""

import json
from collections import defaultdict
from pathlib import Path

ROOT = "/path/to/project/results_all/s1_ehrshot/batch_0_19/MortalityNextAdmission"


def analyze(split: str):
    f = Path(ROOT) / f"dataset_{split}.jsonl"
    by_pid = defaultdict(list)
    n_rows = 0
    with f.open() as fh:
        for line in fh:
            r = json.loads(line)
            n_rows += 1
            pid = r["metadata"]["patient_id"]
            adm_t = r["metadata"]["admission_time"]
            lab = r["labels"]["MortalityNextAdmission"]
            by_pid[pid].append((adm_t, lab))

    # Sort within each patient
    for pid in by_pid:
        by_pid[pid].sort(key=lambda x: x[0])

    # S0: orig
    s0_total = sum(len(v) for v in by_pid.values())
    s0_pos = sum(sum(x[1] for x in v) for v in by_pid.values())

    # S1: drop right-censored alive last visit per patient
    s1_total, s1_pos = 0, 0
    for pid, lst in by_pid.items():
        if not lst:
            continue
        if lst[-1][1] == 0:
            kept = lst[:-1]
        else:
            kept = lst
        s1_total += len(kept)
        s1_pos += sum(x[1] for x in kept)

    # S2: require ≥2 admissions per patient
    s2_total, s2_pos = 0, 0
    for pid, lst in by_pid.items():
        if len(lst) >= 2:
            s2_total += len(lst)
            s2_pos += sum(x[1] for x in lst)

    # S3: S1 ∩ S2 (require ≥2 admissions AND drop right-censored last)
    s3_total, s3_pos = 0, 0
    for pid, lst in by_pid.items():
        if len(lst) < 2:
            continue
        if lst[-1][1] == 0:
            kept = lst[:-1]
        else:
            kept = lst
        s3_total += len(kept)
        s3_pos += sum(x[1] for x in kept)

    return {
        "split": split,
        "n_rows": n_rows,
        "n_patients": len(by_pid),
        "visits_per_patient": s0_total / max(len(by_pid), 1),
        "S0_orig":               {"total": s0_total, "pos": s0_pos, "prev": s0_pos / max(s0_total, 1)},
        "S1_drop_alive_last":    {"total": s1_total, "pos": s1_pos, "prev": s1_pos / max(s1_total, 1)},
        "S2_require_ge2":        {"total": s2_total, "pos": s2_pos, "prev": s2_pos / max(s2_total, 1)},
        "S3_both":               {"total": s3_total, "pos": s3_pos, "prev": s3_pos / max(s3_total, 1)},
    }


def main():
    results = []
    for split in ["train", "val", "test"]:
        print(f"[analyze] {split} ...", flush=True)
        r = analyze(split)
        results.append(r)
        print(f"  done. n_rows={r['n_rows']}, n_patients={r['n_patients']}", flush=True)

    # Print nicely
    print()
    print("=" * 110)
    print(f"  Prevalence under each cohort strategy (MortalityNextAdmission)")
    print("=" * 110)
    print(f"  {'split':<8s}{'strategy':<28s}{'total':>10s}{'pos':>8s}{'prev':>10s}  description")
    print("  " + "-" * 105)
    strategies = [
        ("S0_orig",             "S0. current (no filter)",           "all admissions, last has death1=0 default"),
        ("S1_drop_alive_last",  "S1. drop right-censored alive last","drop last visit per patient IF it has death1=0"),
        ("S2_require_ge2",      "S2. require ≥2 admissions",         "drop patients with only 1 admission"),
        ("S3_both",             "S3. S1 + S2 (KARE-style)",          "require ≥2 visits + drop alive last"),
    ]
    for r in results:
        for key, name, desc in strategies:
            v = r[key]
            print(f"  {r['split']:<8s}{name:<28s}{v['total']:>10d}{v['pos']:>8d}{100 * v['prev']:>9.2f}%  {desc}")
        print()

    out_path = Path(ROOT) / "droplast_prevalence_report.json"
    with out_path.open("w") as f:
        json.dump(results, f, indent=2)
    print(f"Wrote: {out_path}")


if __name__ == "__main__":
    main()
