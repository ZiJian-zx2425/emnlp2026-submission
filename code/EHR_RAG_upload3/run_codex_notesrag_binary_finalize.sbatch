#!/bin/bash
#SBATCH --job-name=codex_bin_finalize
#SBATCH --output=/path/to/project/logs/%x_%j.out
#SBATCH --error=/path/to/project/logs/%x_%j.err
#SBATCH --partition=hpg-default
#SBATCH --cpus-per-task=1
#SBATCH --mem=8gb
#SBATCH --time=00:20:00
#SBATCH --account=ACCOUNT_NAME
#SBATCH --qos=QOS_NAME
set -euo pipefail

# Concatenate per-shard raw JSONLs into one file, then run binary eval.
# Required env: TASK
# Optional: NSHARDS (5), N (500)

TASK="${TASK:?Set TASK=Readmission30d|MortalityNextAdmission}"
NSHARDS="${NSHARDS:-5}"
N="${N:-500}"

PYTHON_BIN="/path/to/workspace/aki_data_processing/emnlp_rag_gemma_qwen35/bin/python"
CODE3="/path/to/project/code/EHR_RAG_upload3"
TASK_ROOT="/path/to/project/results_all/s1_ehrshot/batch_0_19/${TASK}"
OUT_ROOT="${TASK_ROOT}/outcome_codex_gpt5_notesrag_binary_test${N}"
MERGED_JSONL="${OUT_ROOT}/raw/raw_val0_0_test0_${N}.jsonl"
METRICS_JSON="${OUT_ROOT}/results/binary_metrics_notesrag_binary_${N}.json"

# Concatenate shards in order shard0..shardN-1
> "${MERGED_JSONL}"
for s in $(seq 0 $(( NSHARDS - 1 ))); do
  f=$(ls "${OUT_ROOT}/raw/raw_shard${s}_of${NSHARDS}_"*".jsonl" 2>/dev/null | head -1)
  if [[ -z "${f}" ]]; then
    echo "[finalize] FATAL: missing shard ${s} raw file" >&2
    exit 1
  fi
  echo "[finalize] +${f}: $(wc -l < "${f}") rows"
  cat "${f}" >> "${MERGED_JSONL}"
done
echo "[finalize] merged → ${MERGED_JSONL} ($(wc -l < "${MERGED_JSONL}") rows)"

"${PYTHON_BIN}" "${CODE3}/eval_binary_metrics.py" \
    --raw  "${MERGED_JSONL}" \
    --out  "${METRICS_JSON}" \
    --tag  "notesrag_binary_${N}" \
    --task "${TASK}"

echo "✅ finalize done $(date)"
