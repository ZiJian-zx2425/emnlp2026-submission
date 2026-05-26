#!/usr/bin/env python3
"""
Build a sentence-embedding index over the RAM-EHR medical knowledge base
(diseases + procedures + prescriptions). Output:
    {output_dir}/kb_index.npz
        names        : (N,)  display name per entry (e.g. "Acute kidney injury")
        types        : (N,)  one of "disease" | "procedure" | "drug"
        texts        : (N,)  truncated description used for retrieval / shown to LLM
        embeddings   : (N, D) float32 sentence-transformer vectors (L2-normalised)
    {output_dir}/manifest.json   counts and source files
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
from sentence_transformers import SentenceTransformer


RAM_EHR_BASE = Path(
    "/path/to/project/baseline_codes/"
    "2024_ACL_RAM-EHR- Retrieval Augmentation Meets Clinical Predictions"
    " on Electronic Health Records/mimic"
)
SOURCES = [
    ("disease",   RAM_EHR_BASE / "mimic_disease_id_name_gpt_summary.jsonl"),
    ("procedure", RAM_EHR_BASE / "mimic_procedure_id_name_gpt_summary.jsonl"),
    ("drug",      RAM_EHR_BASE / "mimic_prescription_name_gpt_summary.jsonl"),
]
DEF_KEYS = ["mesh_def", "medical_text_def", "wiki_def", "google_kg_def",
            "pubmed_def", "def"]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--model-name",
                   default="sentence-transformers/all-MiniLM-L6-v2")
    p.add_argument(
        "--model-cache",
        default="/path/to/workspace/hf_models",
        help="HF cache dir; the model will be downloaded here on first use.",
    )
    p.add_argument("--max-text-chars", type=int, default=1000,
                   help="Max chars per KB entry text (concatenated definitions).")
    p.add_argument("--batch-size", type=int, default=64)
    return p.parse_args()


def load_source(kind: str, path: Path, max_chars: int):
    """Yield (name, type, text) tuples from one RAM-EHR jsonl file.

    Files are *single JSON dicts* (object-of-objects), not line-delimited.
    """
    obj = json.load(path.open())
    out = []
    for _key, val in obj.items():
        name = str(
            val.get("name") or val.get("drugbank_name") or ""
        ).strip()
        if not name:
            continue
        parts = [name]
        for k in DEF_KEYS:
            v = val.get(k)
            if not v:
                continue
            v = str(v).strip()
            if v:
                parts.append(v)
        text = " ".join(parts)[:max_chars]
        out.append({"name": name, "type": kind, "text": text})
    return out


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    docs = []
    seen = set()  # dedupe by (name.lower(), type)
    counts = {}
    for kind, path in SOURCES:
        if not path.exists():
            raise FileNotFoundError(path)
        rows = load_source(kind, path, args.max_text_chars)
        added = 0
        for r in rows:
            key = (r["name"].lower(), r["type"])
            if key in seen:
                continue
            seen.add(key)
            docs.append(r)
            added += 1
        counts[kind] = added
        print(f"  loaded {kind}: {added} unique entries", flush=True)

    print(f"Total: {len(docs)} entries", flush=True)

    print(f"Loading sentence model: {args.model_name}", flush=True)
    model = SentenceTransformer(args.model_name, cache_folder=args.model_cache)
    texts = [d["text"] for d in docs]
    print(f"Encoding {len(texts)} texts (batch={args.batch_size})...", flush=True)
    emb = model.encode(
        texts,
        batch_size=args.batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    ).astype(np.float32)

    out_npz = args.output_dir / "kb_index.npz"
    np.savez(
        out_npz,
        names=np.array([d["name"] for d in docs]),
        types=np.array([d["type"] for d in docs]),
        texts=np.array(texts),
        embeddings=emb,
    )
    manifest = {
        "n_entries": len(docs),
        "counts_by_type": counts,
        "model_name": args.model_name,
        "embedding_dim": int(emb.shape[1]),
        "max_text_chars": args.max_text_chars,
        "sources": [str(p) for _, p in SOURCES],
    }
    (args.output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n"
    )
    print(f"Wrote {out_npz}  ({emb.nbytes/1e6:.1f} MB)", flush=True)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
