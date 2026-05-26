#!/bin/bash
# Submit the full binary NotesRAG pipeline (sharded into 5 × 100):
#   For each of {Readmission30d, MortalityNextAdmission}:
#     1 prep  (build prompts)
#   --depend on prep-->
#     5 shard (each processes 100 rows of codex inference)
#   --depend on all 5 shards-->
#     1 finalize (merge + eval_binary_metrics)
# Total: 14 jobs.

set -euo pipefail

NSHARDS=5
N=500
CODE3="/path/to/project/code/EHR_RAG_upload3"

# Stable ENV passed to every job
COMMON_EXPORT="ALL,N=${N},NSHARDS=${NSHARDS}"

for TASK in Readmission30d MortalityNextAdmission; do
  echo "===================================================================="
  echo "Submitting pipeline for TASK=${TASK}"
  echo "===================================================================="

  # ─── prep ─────────────────────────────────────────────────────────────
  PREP_JID=$(sbatch --parsable \
      --export="${COMMON_EXPORT},TASK=${TASK}" \
      "${CODE3}/run_codex_notesrag_binary_prep.sbatch")
  echo "  prep        → ${PREP_JID}"

  # ─── 5 shard jobs (depend on prep) ────────────────────────────────────
  SHARD_JIDS=""
  for SHARD in $(seq 0 $(( NSHARDS - 1 ))); do
    JID=$(sbatch --parsable \
        --dependency="afterok:${PREP_JID}" \
        --export="${COMMON_EXPORT},TASK=${TASK},SHARD=${SHARD}" \
        "${CODE3}/run_codex_notesrag_binary_shard.sbatch")
    echo "  shard ${SHARD}     → ${JID}"
    if [[ -z "${SHARD_JIDS}" ]]; then
      SHARD_JIDS="${JID}"
    else
      SHARD_JIDS="${SHARD_JIDS}:${JID}"
    fi
  done

  # ─── finalize (depend on all 5 shards) ────────────────────────────────
  FIN_JID=$(sbatch --parsable \
      --dependency="afterok:${SHARD_JIDS}" \
      --export="${COMMON_EXPORT},TASK=${TASK}" \
      "${CODE3}/run_codex_notesrag_binary_finalize.sbatch")
  echo "  finalize    → ${FIN_JID}"
  echo ""
done

echo "All jobs submitted. Use: squeue -u \$USER  to monitor."
