"""
Filter the Readmission30d admission-level dataset to drop the 3 admissions
whose discharge_time precedes admission_time (clearly malformed MIMIC-IV
records). For these rows the current_events filter [admission_time, pred_t]
is empty AND prior admissions also lack valid events, producing an empty
CLMBR embedding that breaks every downstream baseline.

Backs up the originals to *.unfiltered.bak and rewrites
dataset_{all,train,val,test}.jsonl + manifest.

Run via sbatch (CPU-only) — DO NOT run on login node.
"""
from __future__ import annotations
import argparse
import json
import shutil
from datetime import datetime
from pathlib import Path


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--root",
        type=Path,
        default=Path(
            "/path/to/project/results_all/s1_ehrshot/batch_0_19/Readmission30d"
        ),
    )
    return ap.parse_args()


def parse_ts(s):
    if s is None:
        return None
    s = str(s).replace("T", " ")
    for fmt in (
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%d %H:%M:%S.%f",
        "%Y-%m-%d %H:%M",
        "%Y-%m-%d",
    ):
        try:
            return datetime.strptime(s, fmt)
        except Exception:
            pass
    return None


def is_corrupt(row):
    """A row is corrupt if discharge_time < admission_time."""
    m = row.get("metadata") or {}
    adm = parse_ts(m.get("admission_time"))
    dis = parse_ts(m.get("discharge_time"))
    if adm is None or dis is None:
        return True, "missing admission_time or discharge_time"
    if dis < adm:
        return True, f"discharge_time ({dis}) < admission_time ({adm})"
    return False, ""


def filter_file(src, dst):
    n_total = 0
    n_kept = 0
    n_dropped = 0
    dropped_meta = []
    with src.open("r") as fi, dst.open("w") as fo:
        for line in fi:
            if not line.strip():
                continue
            n_total += 1
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            corrupt, reason = is_corrupt(row)
            if corrupt:
                n_dropped += 1
                m = row.get("metadata") or {}
                dropped_meta.append(
                    {
                        "patient_id": m.get("patient_id"),
                        "encounter_id": m.get("encounter_id"),
                        "admission_time": m.get("admission_time"),
                        "discharge_time": m.get("discharge_time"),
                        "split": m.get("split"),
                        "reason": reason,
                    }
                )
                continue
            n_kept += 1
            fo.write(line)
    return n_total, n_kept, n_dropped, dropped_meta


def main():
    args = parse_args()
    root = args.root
    print(f"[filter] root = {root}", flush=True)
    files = ["dataset_all.jsonl", "dataset_train.jsonl", "dataset_val.jsonl", "dataset_test.jsonl"]
    summary = {}
    all_dropped = []

    for fn in files:
        src = root / fn
        if not src.exists():
            print(f"[skip] {fn} (missing)", flush=True)
            continue
        bak = root / f"{fn}.unfiltered.bak"
        if not bak.exists():
            print(f"[backup] {src.name}  ->  {bak.name}", flush=True)
            shutil.copy2(src, bak)
        else:
            print(f"[backup-already-exists] {bak.name}", flush=True)
        # filter from backup -> original
        tmp = root / f"{fn}.tmp"
        n_total, n_kept, n_dropped, dropped = filter_file(bak, tmp)
        tmp.replace(src)
        print(
            f"[filter] {fn}: total={n_total} kept={n_kept} dropped={n_dropped}",
            flush=True,
        )
        summary[fn] = {"total": n_total, "kept": n_kept, "dropped": n_dropped}
        all_dropped.extend(dropped)

    # update manifest
    manifest_path = root / "dataset_manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
    else:
        manifest = {}
    manifest_bak = root / "dataset_manifest.json.unfiltered.bak"
    if not manifest_bak.exists() and manifest_path.exists():
        shutil.copy2(manifest_path, manifest_bak)

    # recompute counts from filtered split files
    new_counts = {}
    for split in ["train", "val", "test"]:
        f = root / f"dataset_{split}.jsonl"
        if f.exists():
            new_counts[split] = sum(1 for ln in f.open() if ln.strip())
    manifest["counts"] = new_counts
    manifest["filter_applied"] = {
        "reason": "discharge_time < admission_time (malformed MIMIC-IV records)",
        "n_dropped_total": sum(d["dropped"] for d in summary.values() if "dropped" in d),
        "per_file_summary": summary,
        "dropped_rows": all_dropped,
        "applied_at": datetime.now().isoformat(),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"[manifest] updated counts = {new_counts}", flush=True)
    print(f"[manifest] {len(all_dropped) // 4} unique rows dropped (× 4 files = {len(all_dropped)} dropped lines)", flush=True)
    print(f"[manifest] dropped row metadata:", flush=True)
    seen = set()
    for d in all_dropped:
        key = (d.get("patient_id"), d.get("encounter_id"))
        if key in seen:
            continue
        seen.add(key)
        print(f"  pid={d.get('patient_id')} eid={d.get('encounter_id')} adm={d.get('admission_time')} disch={d.get('discharge_time')} split={d.get('split')}", flush=True)


if __name__ == "__main__":
    main()
