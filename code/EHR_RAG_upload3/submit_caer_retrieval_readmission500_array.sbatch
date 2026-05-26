#!/bin/bash
#SBATCH --job-name=readm_caer
#SBATCH --output=/path/to/project/logs/%x_%A_%a.out
#SBATCH --error=/path/to/project/logs/%x_%A_%a.err
#SBATCH --partition=hpg-default
#SBATCH --array=0-4
#SBATCH --cpus-per-task=2
#SBATCH --mem=16gb
#SBATCH --time=02:00:00
#SBATCH --account=ACCOUNT_NAME
#SBATCH --qos=QOS_NAME
set -euo pipefail

METHOD="${METHOD:?Set METHOD}"
PYTHON_BIN="${PYTHON_BIN:-/path/to/workspace/.conda/envs/akienv/bin/python3.13}"
ROOT="/path/to/project"
CODE3="${ROOT}/code/EHR_RAG_upload3"
TRACE_DIR="${ROOT}/paper/research/analyses/trace/readmission_repLR500_trace500_B_top30_5shard_clean"
OUT_ROOT="${ROOT}/paper/research/analyses/trace/caer_retrieval_readmission500/${METHOD}"
NUM_SHARDS="${NUM_SHARDS:-5}"
SHARD_INDEX="${SHARD_INDEX:-${SLURM_ARRAY_TASK_ID:-0}}"
mkdir -p "${OUT_ROOT}"
cd "${ROOT}"

echo "===================================================================="
echo "Date:        $(date)"
echo "Host:        $(hostname)"
echo "METHOD:      ${METHOD}"
echo "SHARD:       ${SHARD_INDEX}/${NUM_SHARDS}"
echo "OUT_ROOT:    ${OUT_ROOT}"
echo "===================================================================="

"${PYTHON_BIN}" "${CODE3}/build_caer_retrieval_evidence.py" \
  --root "${ROOT}/results_all/s1_ehrshot/batch_0_19" \
  --task Readmission30d \
  --trace-dir "${TRACE_DIR}" \
  --method "${METHOD}" \
  --out-jsonl "${OUT_ROOT}/top5_trace_evidence.shard_${SHARD_INDEX}of${NUM_SHARDS}.jsonl" \
  --num-shards "${NUM_SHARDS}" \
  --shard-index "${SHARD_INDEX}" \
  --risk-top-k 30 \
  --top-k 5 \
  --top-factor-k 12

echo "Done $(date)"
