#!/bin/bash
#SBATCH --job-name=fin_tr2k_final
#SBATCH --output=/path/to/project/logs/%x_%j.out
#SBATCH --error=/path/to/project/logs/%x_%j.err
#SBATCH --partition=hpg-default
#SBATCH --cpus-per-task=2
#SBATCH --mem=12gb
#SBATCH --time=02:00:00
#SBATCH --account=ACCOUNT_NAME
#SBATCH --qos=QOS_NAME
set -euo pipefail

ROUTE="${ROUTE:?Set ROUTE=A or B}"
NUM_SHARDS="${NUM_SHARDS:-20}"
PYTHON_BIN="${PYTHON_BIN:-/path/to/workspace/aki_data_processing/conda25/bin/python}"
CODE3="/path/to/project/code/EHR_RAG_upload3"
ROOT="/path/to/project/results_all/s1_ehrshot/batch_0_19/Readmission30d"

if [[ "${ROUTE}" == "A" ]]; then
  RUN_DIR="${ROOT}/outcome_codex_gpt55_D_trace_A_top10_repLR2000"
  OUT_TAG="D_trace_A_top10_gpt55_repLR2000_2000"
elif [[ "${ROUTE}" == "B" ]]; then
  RUN_DIR="${ROOT}/outcome_codex_gpt55_D_trace_B_top30_repLR2000"
  OUT_TAG="D_trace_B_top30_gpt55_repLR2000_2000"
else
  echo "[error] ROUTE must be A or B, got ${ROUTE}" >&2
  exit 2
fi

RAW_DIR="${RUN_DIR}/raw"
MERGED="${RAW_DIR}/raw_test2000.jsonl"
RESULTS="${RUN_DIR}/results"
mkdir -p "${RESULTS}"

: > "${MERGED}"
for s in $(seq 0 $((NUM_SHARDS - 1))); do
  f="${RAW_DIR}/raw_shard_${s}of${NUM_SHARDS}.jsonl"
  if [[ ! -f "${f}" ]]; then
    echo "[error] missing shard ${f}" >&2
    exit 2
  fi
  cat "${f}" >> "${MERGED}"
done

echo "[merge] $(wc -l < "${MERGED}") rows -> ${MERGED}"

"${PYTHON_BIN}" "${CODE3}/run_outcome_codex_proba_short.py" finalize \
  --raw-jsonl "${MERGED}" \
  --out-root "${RESULTS}" \
  --out-tag "${OUT_TAG}" \
  --task Readmission30d

echo "Done $(date)"
