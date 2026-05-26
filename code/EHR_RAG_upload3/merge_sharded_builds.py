"""
Merge 5 shard-split builds into the final batch_0_19 dataset_all.jsonl per task.

After 10 sharded build jobs finish, each task has data scattered across:
  s1_ehrshot/shard_0_3/<TASK>/dataset_{all,train,val,test,raw}.jsonl
  s1_ehrshot/shard_4_7/<TASK>/dataset_*.jsonl
  s1_ehrshot/shard_8_11/<TASK>/dataset_*.jsonl
  s1_ehrshot/shard_12_15/<TASK>/dataset_*.jsonl
  s1_ehrshot/shard_16_19/<TASK>/dataset_*.jsonl

This script concatenates all of those into:
  s1_ehrshot/batch_0_19/<TASK>/dataset_*.jsonl

Each shard's file holds disjoint patients (MEDS shards are patient-disjoint),
so simple concatenation suffices.
"""
import json
import shutil
from pathlib import Path

ROOT = Path("/path/to/project/results_all/s1_ehrshot")
SHARD_RANGES = [(0, 6), (7, 13), (14, 19)]
TASKS = ["LongLengthOfStay", "ICUTransfer"]
SPLIT_FILES = ["dataset_all.jsonl", "dataset_train.jsonl",
               "dataset_val.jsonl", "dataset_test.jsonl", "dataset_raw.jsonl"]

for task in TASKS:
    out_dir = ROOT / "batch_0_19" / task
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n=== merging {task} into {out_dir} ===", flush=True)

    counts = {f: 0 for f in SPLIT_FILES}
    for fn in SPLIT_FILES:
        out_path = out_dir / fn
        with out_path.open("w") as fout:
            for s, e in SHARD_RANGES:
                src = ROOT / f"shard_{s}_{e}" / task / fn
                if not src.exists():
                    print(f"  [warn] missing {src}", flush=True)
                    continue
                n = 0
                with src.open() as fin:
                    for line in fin:
                        if not line.strip():
                            continue
                        fout.write(line if line.endswith("\n") else line + "\n")
                        n += 1
                counts[fn] += n
                print(f"  + {src} → {n} rows", flush=True)
        print(f"  {fn}: total {counts[fn]} rows", flush=True)

    # Use lab_code_selected_bounds.parquet from first shard split (they should all be similar)
    first_bounds = ROOT / f"shard_{SHARD_RANGES[0][0]}_{SHARD_RANGES[0][1]}" / task / "lab_code_selected_bounds.parquet"
    if first_bounds.exists():
        shutil.copy2(first_bounds, out_dir / "lab_code_selected_bounds.parquet")
        print(f"  copied lab_code_selected_bounds.parquet from {first_bounds}", flush=True)

    # Manifest
    manifest = {
        "task": task,
        "counts": {
            "train": counts["dataset_train.jsonl"],
            "val":   counts["dataset_val.jsonl"],
            "test":  counts["dataset_test.jsonl"],
        },
        "shards": [0, 19],
        "merged_from": [f"shard_{s}_{e}" for s, e in SHARD_RANGES],
        "n_total": counts["dataset_all.jsonl"],
        "pred_t_rule": "admission_time + 24h (LoS/ICU); discharge_day_23:59 (Readm)",
        "row_filter": "los_days >= 1.0 (excludes <24h stays for LoS/ICU)",
    }
    (out_dir / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"  wrote manifest: {manifest['counts']}", flush=True)


print("\n[merge] all tasks done", flush=True)
