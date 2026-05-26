#!/bin/bash
#SBATCH --job-name=gen_mort_manifest
#SBATCH --output=/path/to/project/logs/%x_%j.out
#SBATCH --error=/path/to/project/logs/%x_%j.err
#SBATCH --partition=hpg-default
#SBATCH --cpus-per-task=2
#SBATCH --mem=8gb
#SBATCH --time=00:15:00
#SBATCH --account=ACCOUNT_NAME
#SBATCH --qos=QOS_NAME
set -euo pipefail
PY=/path/to/workspace/aki_data_processing/emnlp_rag_gemma_qwen35/bin/python
$PY << 'PYEOF'
import json, random
from pathlib import Path

TASK = "MortalityNextAdmission"
N_POS = 20
N_NEG = 80
SEED = 42
TEST_JSONL = f"/path/to/project/results_all/s1_ehrshot/batch_0_19/{TASK}/dataset_test.jsonl"
ROOT = Path("/path/to/project/results_all/s1_ehrshot/batch_0_19/_examples/opus_4arm_test100_manifests")
CHUNKS_DIR = ROOT / "chunks"
CHUNKS_DIR.mkdir(parents=True, exist_ok=True)

print(f"[1/3] Loading {TEST_JSONL} ...", flush=True)
pos_rows, neg_rows = [], []
n_total = 0
for line in open(TEST_JSONL):
    n_total += 1
    r = json.loads(line)
    g = int(r["labels"][TASK])
    pid = int(r["metadata"]["patient_id"])
    eid = int(r["metadata"]["encounter_id"])
    (pos_rows if g == 1 else neg_rows).append((pid, eid))

print(f"  total={n_total}, pos={len(pos_rows)}, neg={len(neg_rows)}, "
      f"natural_prev={len(pos_rows)/n_total:.4f}", flush=True)

print(f"\n[2/3] Stratified sampling: {N_POS} pos + {N_NEG} neg (seed={SEED})", flush=True)
rng = random.Random(SEED)
pos_pick = rng.sample(pos_rows, N_POS)
neg_pick = rng.sample(neg_rows, N_NEG)
combined = [(pid, eid, 1) for (pid, eid) in pos_pick] + [(pid, eid, 0) for (pid, eid) in neg_pick]
rng.shuffle(combined)
pids = [c[0] for c in combined]
eids = [c[1] for c in combined]
golds = [c[2] for c in combined]

manifest = {
    "task": TASK,
    "seed": SEED,
    "n_target": len(combined),
    "n_total_test": n_total,
    "test_prevalence": len(pos_rows) / n_total,
    "n_pos_in_sample": sum(golds),
    "n_neg_in_sample": len(golds) - sum(golds),
    "sample_prevalence": sum(golds) / len(golds),
    "stratified": True,
    "stratify_note": f"Stratified {N_POS}/{N_NEG} (artificial 20% prev) — natural prev too low",
    "patient_ids": pids,
    "encounter_ids": eids,
    "gold_labels": golds,
}
out_full = ROOT / f"sample_manifest_{TASK}.json"
out_full.write_text(json.dumps(manifest, indent=2))
print(f"  full manifest -> {out_full}", flush=True)

print(f"\n[3/3] Splitting into 10 chunks of 10 each ...", flush=True)
CHUNK_SIZE = 10
n = len(combined)
for s in range(0, n, CHUNK_SIZE):
    e = min(s + CHUNK_SIZE, n)
    sub = dict(manifest)
    sub["patient_ids"] = pids[s:e]
    sub["encounter_ids"] = eids[s:e]
    sub["gold_labels"] = golds[s:e]
    sub["n_target"] = e - s
    sub["chunk_start"] = s
    sub["chunk_end"] = e
    sub["n_pos_in_sample"] = sum(golds[s:e])
    sub["n_neg_in_sample"] = (e-s) - sum(golds[s:e])
    sub["sample_prevalence"] = sum(golds[s:e]) / (e-s)
    out = CHUNKS_DIR / f"sample_manifest_{TASK}_chunk_{s:03d}_{e-1:03d}.json"
    out.write_text(json.dumps(sub, indent=2))
    print(f"  chunk {s:03d}_{e-1:03d}: pos={sub['n_pos_in_sample']}, neg={sub['n_neg_in_sample']}", flush=True)

print(f"\n✅ Done. Manifests in {ROOT}/", flush=True)
PYEOF
echo ""
echo "✅ Done $(date)"
