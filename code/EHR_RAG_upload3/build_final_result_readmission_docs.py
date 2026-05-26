#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import gzip
import json
import os
import re
import time
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path("/path/to/project")
DATA_ROOT = ROOT / "results_all/s1_ehrshot_admissionv4"
MODEL_PATH = (
    ROOT
    / "paper/research/analyses/admissionv4_readmission_lr_variants/l2_lbfgs_C1/linear_model_arrays.npz"
)
NOTES_PATH = Path(
    "/path/to/restricted_data/MIMICIVnotes/physionet.org/files/mimic-iv-note/2.2/note/discharge.csv.gz"
)
OUT_ROOT = ROOT / "final_result/admissionv4_readmission_test500_docs"
BATCHES = [
    "batch_0_19",
    "batch_20_29",
    "batch_30_39",
    "batch_40_49",
    "batch_50_59",
]
TASK = "Readmission30d"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", type=Path, default=DATA_ROOT)
    p.add_argument("--model-path", type=Path, default=MODEL_PATH)
    p.add_argument("--notes-path", type=Path, default=NOTES_PATH)
    p.add_argument("--out-root", type=Path, default=OUT_ROOT)
    p.add_argument("--task", default=TASK)
    p.add_argument("--sample-size", type=int, default=500)
    p.add_argument("--seed", type=int, default=20260520)
    p.add_argument(
        "--prefix-manifest",
        type=Path,
        default=None,
        help="Optional manifest whose sample_indices are kept as the first cases before random expansion.",
    )
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--shard-index", type=int, default=0)
    p.add_argument("--top-k-max", type=int, default=30)
    p.add_argument("--note-max-chars", type=int, default=0, help="0 means keep full note text.")
    p.add_argument("--history-doc-max-chars", type=int, default=0, help="0 means keep full history document.")
    return p.parse_args()


def clean_filename(text: str) -> str:
    text = re.sub(r"[^A-Za-z0-9_.-]+", "_", text)
    return text.strip("_")[:180]


def clip(text: str | None, max_chars: int) -> str:
    value = str(text or "")
    if max_chars and len(value) > max_chars:
        return value[:max_chars].rstrip() + "\n[truncated]"
    return value


def label(row: dict[str, Any], task: str) -> int:
    return int((row.get("labels") or {}).get(task, 0))


def meta(row: dict[str, Any]) -> dict[str, Any]:
    return row.get("metadata") or {}


def retry_open(path: Path, mode: str = "r", attempts: int = 8, delay: float = 5.0):
    last_exc: Exception | None = None
    for attempt in range(attempts):
        try:
            return path.open(mode)
        except OSError as exc:
            last_exc = exc
            print(
                f"[warn] open failed attempt {attempt + 1}/{attempts}: {path}: {exc}",
                flush=True,
            )
            time.sleep(delay * (attempt + 1))
    assert last_exc is not None
    raise last_exc


def load_split(data_root: Path, task: str, split: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    skipped_bad_embedding = 0
    for batch in BATCHES:
        path = data_root / batch / task / f"dataset_{split}.jsonl"
        with retry_open(path) as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                emb = row.get("history_clmbr_embedding")
                if not isinstance(emb, list) or len(emb) != 768:
                    skipped_bad_embedding += 1
                    continue
                md = row.setdefault("metadata", {})
                md.setdefault("admissionv4_batch", batch)
                rows.append(row)
    if skipped_bad_embedding:
        print(
            f"[warn] skipped {skipped_bad_embedding} {split} rows with missing/non-768 CLMBR embeddings",
            flush=True,
        )
    return rows


def load_split_minimal(data_root: Path, task: str, split: str) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
    emb_list: list[list[float]] = []
    labels: list[int] = []
    metas: list[dict[str, Any]] = []
    skipped_bad_embedding = 0
    for batch in BATCHES:
        path = data_root / batch / task / f"dataset_{split}.jsonl"
        with retry_open(path) as f:
            for line_no, line in enumerate(f):
                if not line.strip():
                    continue
                row = json.loads(line)
                emb = row.get("history_clmbr_embedding")
                if not isinstance(emb, list) or len(emb) != 768:
                    skipped_bad_embedding += 1
                    continue
                md = dict(row.get("metadata") or {})
                md.setdefault("admissionv4_batch", batch)
                md["_source_line_no"] = line_no
                emb_list.append(emb)
                labels.append(label(row, task))
                metas.append(md)
    if skipped_bad_embedding:
        print(
            f"[warn] skipped {skipped_bad_embedding} {split} rows with missing/non-768 CLMBR embeddings",
            flush=True,
        )
    return np.asarray(emb_list, dtype=np.float32), np.asarray(labels, dtype=np.int8), metas


def build_sample_indices(n_test: int, sample_size: int, seed: int, prefix_manifest: Path | None) -> np.ndarray:
    prefix: list[int] = []
    if prefix_manifest is not None:
        manifest = json.loads(prefix_manifest.read_text())
        prefix = [int(x) for x in manifest.get("sample_indices", [])]
        if len(prefix) != len(set(prefix)):
            raise SystemExit(f"prefix manifest has duplicate sample_indices: {prefix_manifest}")
        bad = [x for x in prefix if x < 0 or x >= n_test]
        if bad:
            raise SystemExit(f"prefix manifest has out-of-range sample_indices; first={bad[:10]}")
        if len(prefix) > sample_size:
            raise SystemExit(
                f"prefix length {len(prefix)} is larger than requested sample-size {sample_size}"
            )

    remaining_n = sample_size - len(prefix)
    if remaining_n == 0:
        return np.asarray(prefix, dtype=np.int64)

    prefix_set = set(prefix)
    candidates = np.asarray([i for i in range(n_test) if i not in prefix_set], dtype=np.int64)
    rng = np.random.default_rng(seed)
    extra = np.sort(rng.choice(candidates, size=remaining_n, replace=False)).astype(np.int64)
    return np.asarray(prefix, dtype=np.int64) if len(extra) == 0 else np.concatenate(
        [np.asarray(prefix, dtype=np.int64), extra]
    )


def row_from_minimal(embedding: np.ndarray, y: int, md: dict[str, Any], task: str) -> dict[str, Any]:
    return {
        "history_clmbr_embedding": embedding.tolist(),
        "history_document": "",
        "labels": {task: int(y)},
        "metadata": dict(md),
    }


def load_rows_by_hadm(data_root: Path, task: str, split: str, needed_hadm: set[int]) -> dict[int, dict[str, Any]]:
    rows: dict[int, dict[str, Any]] = {}
    if not needed_hadm:
        return rows
    for batch in BATCHES:
        path = data_root / batch / task / f"dataset_{split}.jsonl"
        with retry_open(path) as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                try:
                    hadm = int((row.get("metadata") or {})["encounter_id"])
                except Exception:
                    continue
                if hadm not in needed_hadm:
                    continue
                md = row.setdefault("metadata", {})
                md.setdefault("admissionv4_batch", batch)
                rows[hadm] = row
                if len(rows) >= len(needed_hadm):
                    return rows
    return rows


def emb_matrix(rows: list[dict[str, Any]]) -> np.ndarray:
    return np.asarray([r["history_clmbr_embedding"] for r in rows], dtype=np.float32)


def normalize(x: np.ndarray) -> np.ndarray:
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-12)


def hadm_id(row: dict[str, Any]) -> int:
    return int(meta(row)["encounter_id"])


def patient_id(row: dict[str, Any]) -> int:
    return int(meta(row)["patient_id"])


def stream_notes(notes_path: Path, needed_hadm: set[int], max_chars: int) -> dict[int, str]:
    notes: dict[int, str] = {}
    with gzip.open(notes_path, "rt", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                hadm = int(row.get("hadm_id") or "")
            except ValueError:
                continue
            if hadm not in needed_hadm:
                continue
            text = row.get("text") or ""
            # Keep the latest stored note if duplicates are present.
            prior = notes.get(hadm)
            if prior is None or (row.get("storetime") or "") >= "":
                notes[hadm] = clip(text, max_chars)
            if len(notes) >= len(needed_hadm):
                break
    return notes


def predict_logits(model_obj: dict[str, np.ndarray], rows: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray]:
    x = emb_matrix(rows)
    return predict_logits_matrix(model_obj, x)


def predict_logits_matrix(model_obj: dict[str, np.ndarray], x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    xz = (x - model_obj["scaler_mean"]) / model_obj["scaler_scale"]
    logits = (xz @ model_obj["coef"] + float(model_obj["intercept"][0])).astype(np.float32)
    probs = (1.0 / (1.0 + np.exp(-logits))).astype(np.float32)
    return logits, probs


def current_block(row: dict[str, Any], note: str, logit: float, prob: float, args: argparse.Namespace) -> str:
    md = meta(row)
    return "\n".join(
        [
            "# Current Patient",
            "",
            "## Metadata",
            f"- patient_id: {md.get('patient_id')}",
            f"- encounter_id: {md.get('encounter_id')}",
            f"- split: {md.get('split')}",
            f"- admissionv4_batch: {md.get('admissionv4_batch')}",
            f"- admission_time: {md.get('admission_time')}",
            f"- discharge_time: {md.get('discharge_time')}",
            f"- prediction_time: {md.get('prediction_time')}",
            f"- true_outcome_{args.task}: {label(row, args.task)}",
            f"- clmbr_lr_logit: {logit:.8f}",
            f"- clmbr_lr_probability: {prob:.8f}",
            "",
            "## History Document",
            "",
            "```text",
            clip(row.get("history_document", ""), args.history_doc_max_chars),
            "```",
            "",
            "## Clinical Note",
            "",
            "```text",
            note,
            "```",
            "",
        ]
    )


def neighbor_detail(
    rank: int,
    row: dict[str, Any],
    similarity: float,
    logit: float,
    prob: float,
    note: str,
    args: argparse.Namespace,
) -> str:
    md = meta(row)
    return "\n".join(
        [
            f"### Similar Patient Rank {rank}",
            "",
            f"- cosine_similarity: {similarity:.8f}",
            f"- real_outcome_{args.task}: {label(row, args.task)}",
            f"- clmbr_lr_logit: {logit:.8f}",
            f"- clmbr_lr_probability: {prob:.8f}",
            f"- patient_id: {md.get('patient_id')}",
            f"- encounter_id: {md.get('encounter_id')}",
            f"- split: {md.get('split')}",
            f"- admissionv4_batch: {md.get('admissionv4_batch')}",
            f"- admission_time: {md.get('admission_time')}",
            f"- discharge_time: {md.get('discharge_time')}",
            "",
            "History document:",
            "",
            "```text",
            clip(row.get("history_document", ""), args.history_doc_max_chars),
            "```",
            "",
            "Clinical note:",
            "",
            "```text",
            note,
            "```",
            "",
        ]
    )


def write_case_doc(
    out_path: Path,
    row: dict[str, Any],
    note: str,
    q_logit: float,
    q_prob: float,
    neighbors: list[dict[str, Any]],
    notes: dict[int, str],
    args: argparse.Namespace,
) -> None:
    parts = [
        current_block(row, note, q_logit, q_prob, args),
        "# Similar Patients: Top 5",
        "",
    ]
    for nb in neighbors[:5]:
        parts.append(
            neighbor_detail(
                nb["rank"],
                nb["row"],
                nb["similarity"],
                nb["logit"],
                nb["prob"],
                notes.get(hadm_id(nb["row"]), ""),
                args,
            )
        )
    parts += ["# Similar Patients: Top 10", ""]
    for nb in neighbors[:10]:
        parts.append(
            neighbor_detail(
                nb["rank"],
                nb["row"],
                nb["similarity"],
                nb["logit"],
                nb["prob"],
                notes.get(hadm_id(nb["row"]), ""),
                args,
            )
        )
    parts += ["# Similar Patients: Top 30", ""]
    for nb in neighbors[:30]:
        parts.append(
            neighbor_detail(
                nb["rank"],
                nb["row"],
                nb["similarity"],
                nb["logit"],
                nb["prob"],
                notes.get(hadm_id(nb["row"]), ""),
                args,
            )
        )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(parts), encoding="utf-8")


def main() -> None:
    args = parse_args()
    for attempt in range(5):
        try:
            os.makedirs(args.out_root, exist_ok=True)
            break
        except OSError:
            if attempt == 4:
                raise
            time.sleep(2.0 * (attempt + 1))

    print(f"[setup] data_root={args.data_root}")
    print(f"[setup] model_path={args.model_path}")
    print(f"[setup] notes_path={args.notes_path}")
    print(f"[setup] out_root={args.out_root}")
    print(f"[setup] sample_size={args.sample_size} seed={args.seed}")
    print(f"[setup] shard={args.shard_index}/{args.num_shards}")
    if args.num_shards < 1:
        raise SystemExit("--num-shards must be >= 1")
    if not (0 <= args.shard_index < args.num_shards):
        raise SystemExit("--shard-index must satisfy 0 <= shard_index < num_shards")

    print("[1/7] loading minimal admissionv4 train/test embeddings", flush=True)
    train_x, train_y, train_meta = load_split_minimal(args.data_root, args.task, "train")
    test_x, test_y, test_meta = load_split_minimal(args.data_root, args.task, "test")
    if args.sample_size > len(test_meta):
        raise SystemExit(f"sample-size {args.sample_size} > test rows {len(test_meta)}")

    sample_idx = build_sample_indices(
        n_test=len(test_meta),
        sample_size=args.sample_size,
        seed=args.seed,
        prefix_manifest=args.prefix_manifest,
    )
    all_positions = np.arange(len(sample_idx), dtype=np.int64)
    shard_positions = np.array_split(all_positions, args.num_shards)[args.shard_index]
    sample_idx_shard = sample_idx[shard_positions]
    sample_x = test_x[sample_idx_shard]
    sample_y = test_y[sample_idx_shard]
    sample_meta = [test_meta[int(i)] for i in sample_idx_shard]
    print(
        f"[sample] global_sample={len(sample_idx)} shard_cases={len(sample_meta)} "
        f"position_range={int(shard_positions[0]) if len(shard_positions) else 'empty'}.."
        f"{int(shard_positions[-1]) if len(shard_positions) else 'empty'}",
        flush=True,
    )

    print("[2/7] loading LR model and scoring current/train embeddings", flush=True)
    model_obj = dict(np.load(args.model_path))
    train_logits, train_probs = predict_logits_matrix(model_obj, train_x)
    sample_logits, sample_probs = predict_logits_matrix(model_obj, sample_x)

    print("[3/7] computing CLMBR cosine top30 neighbors", flush=True)
    train_emb = normalize(train_x)
    sample_emb = normalize(sample_x)
    neighbor_refs: list[list[dict[str, Any]]] = []
    needed_test_hadm = {int(m["encounter_id"]) for m in sample_meta}
    needed_train_hadm: set[int] = set()
    for qi, qv in enumerate(sample_emb):
        sims = train_emb @ qv
        idx = np.argpartition(-sims, args.top_k_max)[: args.top_k_max]
        idx = idx[np.argsort(-sims[idx])]
        nbs = []
        for rank, ti in enumerate(idx, start=1):
            ti = int(ti)
            needed_train_hadm.add(int(train_meta[ti]["encounter_id"]))
            nbs.append(
                {
                    "rank": rank,
                    "train_index": ti,
                    "similarity": float(sims[ti]),
                    "logit": float(train_logits[ti]),
                    "prob": float(train_probs[ti]),
                }
            )
        neighbor_refs.append(nbs)

    print(
        f"[4/7] loading full rows for {len(needed_test_hadm)} current and "
        f"{len(needed_train_hadm)} neighbor admissions",
        flush=True,
    )
    full_test_rows = load_rows_by_hadm(args.data_root, args.task, "test", needed_test_hadm)
    full_train_rows = load_rows_by_hadm(args.data_root, args.task, "train", needed_train_hadm)
    if set(full_test_rows) != needed_test_hadm:
        missing = sorted(needed_test_hadm - set(full_test_rows))
        raise RuntimeError(f"Missing full test rows for {len(missing)} admissions; first={missing[:10]}")
    if set(full_train_rows) != needed_train_hadm:
        missing = sorted(needed_train_hadm - set(full_train_rows))
        raise RuntimeError(f"Missing full train rows for {len(missing)} admissions; first={missing[:10]}")

    sample_rows = [full_test_rows[int(m["encounter_id"])] for m in sample_meta]
    neighbor_sets: list[list[dict[str, Any]]] = []
    for nbs in neighbor_refs:
        cur = []
        for nb in nbs:
            ti = int(nb["train_index"])
            hadm = int(train_meta[ti]["encounter_id"])
            rec = dict(nb)
            rec["row"] = full_train_rows[hadm]
            cur.append(rec)
        neighbor_sets.append(cur)
    needed_hadm = needed_test_hadm | needed_train_hadm

    print(f"[5/7] streaming discharge notes for {len(needed_hadm)} unique admissions", flush=True)
    notes = stream_notes(args.notes_path, needed_hadm, args.note_max_chars)
    missing_notes = sorted(needed_hadm - set(notes))
    if missing_notes:
        raise RuntimeError(f"Missing discharge notes for {len(missing_notes)} admissions; first={missing_notes[:10]}")

    print("[6/7] writing per-case markdown documents and JSONL index", flush=True)
    index_path = (
        args.out_root / "case_index.jsonl"
        if args.num_shards == 1
        else args.out_root / f"case_index_shard{args.shard_index:02d}of{args.num_shards:02d}.jsonl"
    )
    with index_path.open("w", encoding="utf-8") as index_out:
        for local_i, (position, source_i, row, q_logit, q_prob, nbs) in enumerate(
            zip(
                shard_positions.tolist(),
                sample_idx_shard.tolist(),
                sample_rows,
                sample_logits,
                sample_probs,
                neighbor_sets,
            ),
            start=1,
        ):
            out_i = int(position) + 1
            md = meta(row)
            case_dir_name = clean_filename(
                f"index_{out_i:03d}_patient{patient_id(row)}_admission{hadm_id(row)}"
            )
            case_dir = args.out_root / case_dir_name
            out_path = case_dir / "case.md"
            write_case_doc(out_path, row, notes[hadm_id(row)], float(q_logit), float(q_prob), nbs, notes, args)
            rec = {
                "case_number": out_i,
                "local_shard_case_number": local_i,
                "shard_index": args.shard_index,
                "num_shards": args.num_shards,
                "source_test_index": int(source_i),
                "case_dir": str(case_dir),
                "document_path": str(out_path),
                "patient_id": patient_id(row),
                "encounter_id": hadm_id(row),
                "true_outcome": label(row, args.task),
                "clmbr_lr_logit": float(q_logit),
                "clmbr_lr_probability": float(q_prob),
                "admission_time": md.get("admission_time"),
                "discharge_time": md.get("discharge_time"),
                "prediction_time": md.get("prediction_time"),
                "top5": [
                    {
                        "rank": nb["rank"],
                        "train_index": nb["train_index"],
                        "patient_id": patient_id(nb["row"]),
                        "encounter_id": hadm_id(nb["row"]),
                        "similarity": nb["similarity"],
                        "true_outcome": label(nb["row"], args.task),
                        "clmbr_lr_logit": nb["logit"],
                        "clmbr_lr_probability": nb["prob"],
                    }
                    for nb in nbs[:5]
                ],
                "top10": [
                    {
                        "rank": nb["rank"],
                        "train_index": nb["train_index"],
                        "patient_id": patient_id(nb["row"]),
                        "encounter_id": hadm_id(nb["row"]),
                        "similarity": nb["similarity"],
                        "true_outcome": label(nb["row"], args.task),
                        "clmbr_lr_logit": nb["logit"],
                        "clmbr_lr_probability": nb["prob"],
                    }
                    for nb in nbs[:10]
                ],
                "top30": [
                    {
                        "rank": nb["rank"],
                        "train_index": nb["train_index"],
                        "patient_id": patient_id(nb["row"]),
                        "encounter_id": hadm_id(nb["row"]),
                        "similarity": nb["similarity"],
                        "true_outcome": label(nb["row"], args.task),
                        "clmbr_lr_logit": nb["logit"],
                        "clmbr_lr_probability": nb["prob"],
                    }
                    for nb in nbs[:30]
                ],
            }
            index_out.write(json.dumps(rec, ensure_ascii=False) + "\n")

    manifest = {
        "task": args.task,
        "data_root": str(args.data_root),
        "model_path": str(args.model_path),
        "notes_path": str(args.notes_path),
        "out_root": str(args.out_root),
        "case_directories_root": str(args.out_root),
        "case_index": str(index_path),
        "sample_size": args.sample_size,
        "seed": args.seed,
        "prefix_manifest": str(args.prefix_manifest) if args.prefix_manifest else None,
        "prefix_sample_size": (
            len(json.loads(args.prefix_manifest.read_text()).get("sample_indices", []))
            if args.prefix_manifest
            else 0
        ),
        "num_shards": args.num_shards,
        "shard_index": args.shard_index,
        "shard_sample_size": len(sample_rows),
        "top_k_sets": [5, 10, 30],
        "note_max_chars": args.note_max_chars,
        "history_doc_max_chars": args.history_doc_max_chars,
        "n_train_rows": len(train_meta),
        "n_test_rows": len(test_meta),
        "n_unique_notes_loaded": len(notes),
        "lr_variant": "l2_lbfgs_C1",
        "sample_indices": [int(x) for x in sample_idx.tolist()],
        "shard_sample_indices": [int(x) for x in sample_idx_shard.tolist()],
    }
    manifest_path = (
        args.out_root / "manifest.json"
        if args.num_shards == 1
        else args.out_root / f"manifest_shard{args.shard_index:02d}of{args.num_shards:02d}.json"
    )
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print("[7/7] done", flush=True)
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
