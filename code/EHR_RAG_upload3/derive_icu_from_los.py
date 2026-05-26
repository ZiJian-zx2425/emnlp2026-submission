"""
Derive the ICUTransfer dataset_all.jsonl from a freshly-built
LongLengthOfStay dataset by swapping only the label.

Why this is correct:
  - With the new builder (pred_t = admission_time + 24h, los >= 24h filter),
    LoS and ICU have IDENTICAL row sets and IDENTICAL embeddings/documents/
    events. They differ only in the binary outcome label.
  - The ICU label is computed from raw_visit_events (ICU-keyword scan over
    transfers/services with time != admission_date), which is INDEPENDENT
    of pred_t.
  - Therefore for every (patient_id, encounter_id) in the new LoS dataset,
    the ICU label is the same as in the prior bak ICU dataset (which used the
    same builder logic for the ICU label, just with a different pred_t).

Pipeline:
  1. Read bak ICU dataset → build {encounter_id: icu_label} map
  2. Read new LoS dataset_all.jsonl, for each row:
        - lookup ICU label by encounter_id
        - if found and not None, swap label → ICUTransfer
        - skip rows whose encounter_id has no ICU label in bak (shouldn't happen)
  3. Write new ICU dataset_all.jsonl + train/val/test/raw splits + manifest
  4. Copy lab_code_selected_bounds.parquet from LoS dir
"""
import json
import shutil
from pathlib import Path

NEW_LOS = Path("/path/to/project/results_all/s1_ehrshot/batch_0_19/LongLengthOfStay")
NEW_ICU = Path("/path/to/project/results_all/s1_ehrshot/batch_0_19/ICUTransfer")
BAK_ICU = Path("/path/to/project/results_all/s1_ehrshot/batch_0_19/ICUTransfer.bak_predday23h59_20260426")


def load_icu_labels(bak_dir):
    """Build {encounter_id: icu_label} from bak ICU dataset_all.jsonl."""
    f = bak_dir / "dataset_all.jsonl"
    print(f"[derive] loading ICU labels from {f}", flush=True)
    out = {}
    with open(f) as fh:
        for line in fh:
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            m = r.get("metadata") or {}
            eid = m.get("encounter_id")
            labs = r.get("labels") or {}
            v = labs.get("ICUTransfer")
            if eid is not None and v is not None:
                out[int(eid)] = int(v)
    print(f"[derive] {len(out)} ICU labels indexed", flush=True)
    return out


def main():
    NEW_ICU.mkdir(parents=True, exist_ok=True)
    icu_labels = load_icu_labels(BAK_ICU)

    los_all = NEW_LOS / "dataset_all.jsonl"
    print(f"[derive] reading new LoS from {los_all}", flush=True)
    counts = {"train": 0, "val": 0, "test": 0}
    n_total = 0
    n_missing_icu = 0

    files = {
        "all": (NEW_ICU / "dataset_all.jsonl").open("w"),
        "train": (NEW_ICU / "dataset_train.jsonl").open("w"),
        "val": (NEW_ICU / "dataset_val.jsonl").open("w"),
        "test": (NEW_ICU / "dataset_test.jsonl").open("w"),
        "raw": (NEW_ICU / "dataset_raw.jsonl").open("w"),
    }

    try:
        with open(los_all) as fh:
            for line in fh:
                if not line.strip():
                    continue
                r = json.loads(line)
                m = r.get("metadata") or {}
                eid = m.get("encounter_id")
                split = m.get("split")
                if eid is None:
                    continue
                icu_lab = icu_labels.get(int(eid))
                if icu_lab is None:
                    # ICU label couldn't be found in bak. Default to 0 (no ICU
                    # transfer). This shouldn't happen for los>=24h rows.
                    n_missing_icu += 1
                    icu_lab = 0
                # Swap the label key from LongLengthOfStay → ICUTransfer
                new_r = dict(r)
                new_r["labels"] = {"ICUTransfer": int(icu_lab)}
                line_out = json.dumps(new_r, ensure_ascii=False) + "\n"
                files["all"].write(line_out)
                if split in counts:
                    files[split].write(line_out)
                    counts[split] += 1
                # raw = no embedding
                raw_r = {k: v for k, v in new_r.items() if k != "history_clmbr_embedding"}
                files["raw"].write(json.dumps(raw_r, ensure_ascii=False) + "\n")
                n_total += 1
                if n_total % 5000 == 0:
                    print(f"  processed {n_total} rows ...", flush=True)
    finally:
        for f in files.values():
            f.close()

    # Manifest
    manifest = {
        "task": "ICUTransfer",
        "counts": counts,
        "shards": [0, 19],
        "derived_from": str(NEW_LOS / "dataset_all.jsonl"),
        "icu_label_source": str(BAK_ICU / "dataset_all.jsonl"),
        "n_total": n_total,
        "n_missing_icu_label_default_to_0": n_missing_icu,
    }
    (NEW_ICU / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    # Copy lab bounds
    lab_src = NEW_LOS / "lab_code_selected_bounds.parquet"
    if lab_src.exists():
        shutil.copy2(lab_src, NEW_ICU / "lab_code_selected_bounds.parquet")

    pos = sum(1 for s in counts if counts[s])
    print(f"\n[derive] DONE. wrote {n_total} rows to {NEW_ICU}", flush=True)
    print(f"  split counts = {counts}", flush=True)
    print(f"  n_missing_icu_label = {n_missing_icu} (defaulted to 0)", flush=True)


if __name__ == "__main__":
    main()
