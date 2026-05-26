"""
Post-process history_document field in dataset_*.jsonl files to apply the
v7 long-style transformations directly to stored data:

  1. Strip patient/encounter/admission ID scaffolding lines
  2. Replace absolute dates "YYYY-MM-DD (time from admission: N days)"
     with "at last (N+1) days" (relative to per-row prediction_time)

After this script runs, history_document in dataset_*.jsonl is already in
v7 form, so downstream consumers don't need any extra cleaning.

Backups: copies original to <file>.preV7.bak before overwriting.
"""
import json
import re
import shutil
import sys
from datetime import datetime
from pathlib import Path

CODE3 = Path("/path/to/project/code/EHR_RAG_upload3")
sys.path.insert(0, str(CODE3))
from run_outcome_codex_proba_short import _clean_history_doc

PATHS = [
    "/path/to/project/results_all/s1_ehrshot/batch_0_19/LongLengthOfStay",
    "/path/to/project/results_all/s1_ehrshot/batch_0_19/ICUTransfer",
    "/path/to/project/results_all/s1_ehrshot/batch_0_19/Readmission30d",
]
FILES = [
    "dataset_all.jsonl",
    "dataset_train.jsonl",
    "dataset_val.jsonl",
    "dataset_test.jsonl",
    "dataset_raw.jsonl",
]


def process_file(src):
    src = Path(src)
    bak = src.with_suffix(src.suffix + ".preV7.bak")
    if not bak.exists():
        print(f"  [backup] {src.name} → {bak.name}", flush=True)
        shutil.copy2(src, bak)
    tmp = src.with_suffix(src.suffix + ".tmp")
    n = 0
    n_changed = 0
    with bak.open() as fin, tmp.open("w") as fout:
        for line in fin:
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            doc = r.get("history_document")
            pred_time = (r.get("metadata") or {}).get("prediction_time")
            if doc is not None:
                new_doc = _clean_history_doc(doc, pred_time)
                if new_doc != doc:
                    n_changed += 1
                r["history_document"] = new_doc
            fout.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
            n += 1
    tmp.replace(src)
    print(f"  [done] {src.name}: {n} rows, {n_changed} history_document changed", flush=True)


for root in PATHS:
    print(f"\n=== {root} ===", flush=True)
    for fn in FILES:
        p = Path(root) / fn
        if not p.exists():
            print(f"  [skip] {p}", flush=True)
            continue
        process_file(p)

print("\n[v7] done", flush=True)
