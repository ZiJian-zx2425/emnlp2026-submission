#!/usr/bin/env python3
"""
Prepare prompts JSONL for CLMBR-cosine RAG with discharge-summary notes.

Pipeline:
  1. Load training CLMBR embeddings + outcomes + hadm_ids, filtered to those
     with matching discharge summaries.
  2. Load first N test rows, filtered to those with matching DS.
  3. Stream MIMIC-IV-Note discharge.csv.gz, keep only the hadm_ids we need.
  4. For each test patient:
       a. Compute CLMBR cosine vs train pool.
       b. Top-K most similar train patients.
       c. Build a prompt with:
            - Task definition
            - K similar patients' discharge summaries + their known outcomes
            - Current patient's discharge summary
            - JSON output instruction
  5. Write prompts JSONL.

Usage:
    python prepare_notes_rag_prompts.py \
        --task Readmission30d \
        --n-test 500 \
        --top-k 5 \
        --out-prompts <path>
"""

import argparse
import csv
import gzip
import json
import sys
import time
from pathlib import Path

import numpy as np

NOTES_PATH = "/path/to/restricted_data/MIMICIVnotes/physionet.org/files/mimic-iv-note/2.2/note/discharge.csv.gz"
NOTE_INDEX_PATH = "/path/to/project/results_all/s1_ehrshot/batch_0_19/note_hadm_map.json"
COHORT_ROOT = Path("/path/to/project/results_all/s1_ehrshot/batch_0_19")

# Per-task plain-English label + system prompt content (mirrors existing prompts)
TASK_META = {
    "Readmission30d": {
        "outcome_label_0": "no 30-day readmission",
        "outcome_label_1": "30-day readmission",
        "outcome_phrase":  "30-day readmission",
    },
    "MortalityNextAdmission": {
        "outcome_label_0": "no in-hospital death during the next admission",
        "outcome_label_1": "in-hospital death during the next admission",
        "outcome_phrase":  "next-admission in-hospital mortality",
    },
}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--task", required=True, choices=list(TASK_META.keys()))
    p.add_argument("--n-test", type=int, default=500)
    p.add_argument("--top-k", type=int, default=5)
    p.add_argument("--out-prompts", required=True, type=Path)
    p.add_argument("--max-note-chars", type=int, default=8000,
                   help="Truncate each discharge summary to this many chars (default 8000).")
    p.add_argument("--binary", action="store_true",
                   help="Force LLM to output a single 0/1 decision instead of a probability.")
    return p.parse_args()


def load_train_data(task: str, hadm_with_notes: set) -> tuple:
    """Return (hadm_ids np.int64, embeddings (N,768), outcomes np.int8)."""
    f = COHORT_ROOT / task / "dataset_train.jsonl"
    hadm_list, emb_list, out_list = [], [], []
    n = 0
    with f.open() as fh:
        for line in fh:
            r = json.loads(line)
            m = r.get("metadata") or {}
            hadm = m.get("encounter_id")
            if hadm is None:
                continue
            hadm = int(hadm)
            if hadm not in hadm_with_notes:
                continue
            emb = r.get("history_clmbr_embedding")
            if emb is None or len(emb) != 768:
                continue
            outcome = r.get("labels", {}).get(task)
            if outcome is None:
                continue
            hadm_list.append(hadm)
            emb_list.append(emb)
            out_list.append(int(outcome))
            n += 1
            if n % 5000 == 0:
                print(f"  loaded {n} train rows ...", flush=True)
    hadm_arr = np.asarray(hadm_list, dtype=np.int64)
    emb_arr = np.asarray(emb_list, dtype=np.float32)
    out_arr = np.asarray(out_list, dtype=np.int8)
    return hadm_arr, emb_arr, out_arr


def load_test_data(task: str, hadm_with_notes: set, n_target: int) -> list:
    """Return list of (hadm_id, emb (768,), outcome, patient_id, metadata)."""
    f = COHORT_ROOT / task / "dataset_test.jsonl"
    rows = []
    with f.open() as fh:
        for line in fh:
            r = json.loads(line)
            m = r.get("metadata") or {}
            hadm = m.get("encounter_id")
            if hadm is None:
                continue
            hadm = int(hadm)
            if hadm not in hadm_with_notes:
                continue
            emb = r.get("history_clmbr_embedding")
            if emb is None or len(emb) != 768:
                continue
            outcome = r.get("labels", {}).get(task)
            if outcome is None:
                continue
            rows.append({
                "hadm_id": hadm,
                "emb": np.asarray(emb, dtype=np.float32),
                "outcome": int(outcome),
                "patient_id": int(m["patient_id"]),
                "metadata": m,
            })
            if len(rows) >= n_target:
                break
    return rows


def stream_notes(needed_hadm: set, max_chars: int) -> dict:
    """Stream discharge.csv.gz, return hadm_id → truncated text."""
    note_texts = {}
    n = 0
    t0 = time.time()
    with gzip.open(NOTES_PATH, "rt") as f:
        reader = csv.DictReader(f)
        for row in reader:
            n += 1
            try:
                hadm = int(row.get("hadm_id"))
            except (ValueError, TypeError):
                continue
            if hadm in needed_hadm:
                text = row.get("text", "") or ""
                if max_chars and len(text) > max_chars:
                    text = text[:max_chars] + "\n... [TRUNCATED for token budget]"
                # Keep latest note per hadm if multiple exist
                note_texts[hadm] = text
            if n % 50000 == 0:
                print(f"  scanned {n} note rows, kept {len(note_texts)} so far "
                      f"({time.time()-t0:.0f}s)", flush=True)
    print(f"  done. {n} note rows scanned, {len(note_texts)} hadm_ids matched, "
          f"{time.time()-t0:.0f}s", flush=True)
    return note_texts


def build_user_prompt(task: str, current_meta: dict, current_note: str,
                      neighbors: list, top_k: int, binary: bool = False) -> str:
    """
    neighbors: list of dicts with keys: hadm_id, note_text, outcome (int),
               similarity (float).
    """
    meta = TASK_META[task]
    L = [
        "=" * 60,
        "# OVERALL TASK",
        "=" * 60,
        f"Clinical Outcome Prediction: {task}",
        "",
        "Label Definition:",
        f"- 0 = {meta['outcome_label_0']}",
        f"- 1 = {meta['outcome_label_1']}",
        "",
        "=" * 60,
        f"# REFERENCE: {top_k} SIMILAR PATIENTS FROM DATABASE (with known outcomes)",
        "# These are NOT the patient you must predict. They are retrieved nearest-",
        "# neighbours by CLMBR cosine similarity. Each neighbour's discharge",
        "# summary is shown along with its known outcome.",
        "=" * 60,
    ]
    for idx, nb in enumerate(neighbors, start=1):
        L.append(
            f"--- NEIGHBOR {idx}  (similarity={nb['similarity']:.3f}, "
            f"outcome={nb['outcome']}: "
            f"{meta['outcome_label_1'] if nb['outcome']==1 else meta['outcome_label_0']}) ---"
        )
        L.append(nb["note_text"])
        L.append("")
    L.extend([
        "=" * 60,
        "# THE PATIENT TO PREDICT",
        "# Their discharge summary is below — predict their outcome.",
        "=" * 60,
        current_note,
        "",
        "=" * 60,
        "# YOUR TASK",
        "=" * 60,
        f"Think about whether the current patient is more likely 0 ({meta['outcome_label_0']}) "
        f"or 1 ({meta['outcome_label_1']}).",
    ])
    if binary:
        L.extend([
            "After your reasoning, you MUST commit to a single decision "
            "(no ranges, no probability, no hedging).",
            'Output ONLY valid JSON with one key: "decision".',
            "The value must be exactly 0 or 1 (integer).",
            'Example: {"decision": 1}',
        ])
    else:
        L.extend([
            "After your reasoning, output ONLY valid JSON with one key: probability.",
            "The value should be a real number in [0.0, 1.0].",
        ])
    return "\n".join(L)


def main():
    args = parse_args()
    args.out_prompts.parent.mkdir(parents=True, exist_ok=True)

    print(f"[1/5] Loading note hadm_id index ...", flush=True)
    with open(NOTE_INDEX_PATH) as f:
        hadm_with_notes = set(int(h) for h in json.load(f).keys())
    print(f"  {len(hadm_with_notes)} hadm_ids have at least one DS note", flush=True)

    print(f"\n[2/5] Loading train pool for {args.task} ...", flush=True)
    train_hadm, train_emb, train_outcome = load_train_data(args.task, hadm_with_notes)
    print(f"  train pool: {len(train_hadm)} admissions, "
          f"{train_outcome.sum()} positives ({100*train_outcome.mean():.2f}%)", flush=True)

    print(f"\n[3/5] Loading first {args.n_test} test rows (with notes) ...", flush=True)
    test_rows = load_test_data(args.task, hadm_with_notes, args.n_test)
    print(f"  test rows kept: {len(test_rows)}", flush=True)
    if len(test_rows) < args.n_test:
        print(f"  ⚠ wanted {args.n_test} but only {len(test_rows)} test rows have notes",
              flush=True)

    print(f"\n[4/5] Streaming discharge notes ...", flush=True)
    needed = set(train_hadm.tolist())
    for r in test_rows:
        needed.add(r["hadm_id"])
    print(f"  loading text for {len(needed)} unique hadm_ids "
          f"(truncating to {args.max_note_chars} chars each) ...", flush=True)
    note_texts = stream_notes(needed, args.max_note_chars)
    print(f"  loaded {len(note_texts)} note texts", flush=True)

    print(f"\n[5/5] Building prompts (CLMBR cosine top-{args.top_k}) ...", flush=True)
    # Normalize train emb for cosine similarity
    norms = np.linalg.norm(train_emb, axis=1, keepdims=True)
    norms[norms < 1e-8] = 1.0
    train_emb_n = train_emb / norms

    n_written = 0
    n_skipped_no_note = 0
    with args.out_prompts.open("w") as fout:
        for i, tr in enumerate(test_rows):
            cur_note = note_texts.get(tr["hadm_id"], "")
            if not cur_note:
                n_skipped_no_note += 1
                continue
            emb = tr["emb"]
            emb_norm = emb / max(np.linalg.norm(emb), 1e-8)
            sims = train_emb_n @ emb_norm                    # (N_train,)
            # Exclude exact same hadm_id (test sometimes overlaps with train? not here, but safe)
            mask_same = train_hadm == tr["hadm_id"]
            sims[mask_same] = -1e9
            k = min(args.top_k, len(sims))
            top_idx = np.argpartition(-sims, k - 1)[:k]
            top_idx = top_idx[np.argsort(-sims[top_idx])]

            neighbors = []
            for j in top_idx:
                neighbors.append({
                    "hadm_id": int(train_hadm[j]),
                    "note_text": note_texts.get(int(train_hadm[j]), ""),
                    "outcome": int(train_outcome[j]),
                    "similarity": float(sims[j]),
                })
            # Drop neighbors missing notes (rare)
            neighbors = [nb for nb in neighbors if nb["note_text"]]
            if len(neighbors) < args.top_k:
                # back-fill from next-best
                used = {nb["hadm_id"] for nb in neighbors}
                extra_sorted = np.argsort(-sims)
                for j in extra_sorted:
                    if int(train_hadm[j]) in used: continue
                    if not note_texts.get(int(train_hadm[j])): continue
                    used.add(int(train_hadm[j]))
                    neighbors.append({
                        "hadm_id": int(train_hadm[j]),
                        "note_text": note_texts.get(int(train_hadm[j])),
                        "outcome": int(train_outcome[j]),
                        "similarity": float(sims[j]),
                    })
                    if len(neighbors) >= args.top_k: break

            user_prompt = build_user_prompt(
                task=args.task,
                current_meta=tr["metadata"],
                current_note=cur_note,
                neighbors=neighbors,
                top_k=args.top_k,
                binary=args.binary,
            )
            row = {
                "task": args.task,
                "split": "test",
                "index": i,
                "patient_id": tr["patient_id"],
                "encounter_id": tr["hadm_id"],
                "gold": tr["outcome"],
                "system_prompt": "You are an experienced clinical outcome predictor. Return strict JSON only.",
                "user_prompt": user_prompt,
            }
            fout.write(json.dumps(row) + "\n")
            n_written += 1
            if (i + 1) % 50 == 0:
                print(f"  wrote {n_written} prompts (processed {i+1} test rows)", flush=True)

    print(f"\n✅ Done.")
    print(f"  wrote {n_written} prompts → {args.out_prompts}")
    print(f"  skipped {n_skipped_no_note} test rows lacking note text")


if __name__ == "__main__":
    main()
