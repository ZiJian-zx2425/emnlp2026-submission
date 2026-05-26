#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import shutil
from collections import Counter
from pathlib import Path


ROOT = Path("/path/to/project")
SRC_ROOT = ROOT / "results_all/s1_ehrshot_admissiov3"
OUT_ROOT = ROOT / "results_all/s1_ehrshot_admissionv4"
NOTE_INDEX = ROOT / "results_all/s1_ehrshot/batch_0_19/note_hadm_map.json"

BATCHES = [
    "batch_0_19",
    "batch_20_29",
    "batch_30_39",
    "batch_40_49",
    "batch_50_59",
]
TASKS = ["Readmission30d", "MortalityNextAdmission"]
DATASET_FILES = [
    "dataset_all.jsonl",
    "dataset_raw.jsonl",
    "dataset_train.jsonl",
    "dataset_val.jsonl",
    "dataset_test.jsonl",
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--array-index", type=int)
    p.add_argument("--batch", choices=BATCHES)
    p.add_argument("--task", choices=TASKS)
    p.add_argument("--src-root", type=Path, default=SRC_ROOT)
    p.add_argument("--out-root", type=Path, default=OUT_ROOT)
    p.add_argument("--note-index", type=Path, default=NOTE_INDEX)
    args = p.parse_args()
    if args.array_index is not None:
        pairs = [(b, t) for b in BATCHES for t in TASKS]
        if args.array_index < 0 or args.array_index >= len(pairs):
            raise SystemExit(f"--array-index must be 0..{len(pairs) - 1}")
        args.batch, args.task = pairs[args.array_index]
    if not args.batch or not args.task:
        raise SystemExit("Provide --array-index or both --batch and --task")
    return args


def load_note_index(path: Path) -> dict[int, list[dict]]:
    raw = json.loads(path.read_text())
    return {int(hadm): notes for hadm, notes in raw.items()}


def get_hadm(row: dict) -> int | None:
    try:
        return int((row.get("metadata") or {})["encounter_id"])
    except Exception:
        return None


def filter_jsonl(src: Path, dst: Path, task: str, note_index: dict[int, list[dict]]) -> dict:
    stats = Counter()
    examples = []
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    dst.parent.mkdir(parents=True, exist_ok=True)

    with src.open() as fin, tmp.open("w") as fout:
        for line_no, line in enumerate(fin, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            stats["rows_in"] += 1
            hadm = get_hadm(row)
            if hadm is None:
                stats["drop_missing_hadm"] += 1
                continue
            notes = note_index.get(hadm)
            if not notes:
                stats["drop_no_discharge_note"] += 1
                continue

            label = int((row.get("labels") or {}).get(task, 0))
            stats["rows_out"] += 1
            stats[f"label:{label}"] += 1
            md = row.setdefault("metadata", {})
            md["admissionv4_filter"] = "has_mimiciv_note_2_2_discharge_summary"
            md["admissionv4_note_count"] = len(notes)
            md["admissionv4_discharge_notes"] = notes
            if len(examples) < 10:
                examples.append(
                    {
                        "line": line_no,
                        "patient_id": md.get("patient_id"),
                        "encounter_id": hadm,
                        "label": label,
                        "note_count": len(notes),
                        "first_note": notes[0] if notes else None,
                    }
                )
            fout.write(json.dumps(row, separators=(",", ":")) + "\n")

    tmp.replace(dst)
    return {"file": src.name, "stats": dict(stats), "kept_examples": examples}


def write_manifest(
    src_dir: Path,
    out_dir: Path,
    batch: str,
    task: str,
    note_index_path: Path,
    reports: list[dict],
) -> None:
    manifest = {}
    src_manifest = src_dir / "dataset_manifest.json"
    if src_manifest.exists():
        manifest = json.loads(src_manifest.read_text())
    manifest.update(
        {
            "task": task,
            "source_dataset": str(src_dir),
            "admissionv4_output": str(out_dir),
            "admissionv4_batch": batch,
            "admissionv4_note_index": str(note_index_path),
            "admissionv4_filter_rule": (
                "Keep only admissions with at least one MIMIC-IV-Note 2.2 discharge "
                "summary matched by hadm_id. Labels/features are inherited from "
                "admission v3; no note text is copied into the dataset."
            ),
            "admissionv4_file_reports": reports,
        }
    )
    (out_dir / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def main() -> None:
    args = parse_args()
    src_dir = args.src_root / args.batch / args.task
    out_dir = args.out_root / args.batch / args.task
    if not src_dir.exists():
        raise SystemExit(f"Missing source directory: {src_dir}")
    note_index = load_note_index(args.note_index)
    print(f"[admissionv4] batch={args.batch} task={args.task}")
    print(f"[admissionv4] source={src_dir}")
    print(f"[admissionv4] output={out_dir}")
    print(f"[admissionv4] note_index={args.note_index} hadm={len(note_index)}")

    reports = []
    for name in DATASET_FILES:
        src = src_dir / name
        if src.exists():
            print(f"[admissionv4] filtering {src} -> {out_dir / name}", flush=True)
            reports.append(filter_jsonl(src, out_dir / name, args.task, note_index))

    aux = src_dir / "lab_code_selected_bounds.parquet"
    if aux.exists():
        shutil.copy2(aux, out_dir / aux.name)
    write_manifest(src_dir, out_dir, args.batch, args.task, args.note_index, reports)
    print(json.dumps({"batch": args.batch, "task": args.task, "reports": reports}, indent=2))


if __name__ == "__main__":
    main()
