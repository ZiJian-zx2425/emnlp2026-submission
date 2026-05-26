#!/bin/bash
#SBATCH --job-name=readm_exp_caer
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

METHOD="${METHOD:?Set METHOD=temporal_motif|pp_temporal_motif}"
PYTHON_BIN="${PYTHON_BIN:-/path/to/workspace/.conda/envs/akienv/bin/python3.13}"
ROOT="/path/to/project"
CODE3="${ROOT}/code/EHR_RAG_upload3"
TRACE_ROOT="${ROOT}/paper/research/analyses/trace"
EXP_ROOT="${TRACE_ROOT}/expanded_0_59_readmission500"
L0_JSONL="${EXP_ROOT}/l0/expanded_L0_top30.jsonl"
QUERY_TRACE_DIR="${TRACE_ROOT}/readmission_repLR500_trace500_B_top30_5shard_clean"
CANDIDATE_TRACE_DIR="${EXP_ROOT}/candidate_traces_top30"
OUT_ROOT="${EXP_ROOT}/${METHOD}"
NUM_SHARDS="${NUM_SHARDS:-5}"
SHARD_INDEX="${SHARD_INDEX:-${SLURM_ARRAY_TASK_ID:-0}}"
mkdir -p "${OUT_ROOT}"
cd "${ROOT}"

echo "===================================================================="
echo "Date:        $(date)"
echo "Host:        $(hostname)"
echo "METHOD:      ${METHOD}"
echo "SHARD:       ${SHARD_INDEX}/${NUM_SHARDS}"
echo "L0_JSONL:    ${L0_JSONL}"
echo "CAND_TRACE:  ${CANDIDATE_TRACE_DIR}"
echo "OUT_ROOT:    ${OUT_ROOT}"
echo "===================================================================="

"${PYTHON_BIN}" "${CODE3}/build_expanded_caer_retrieval_evidence.py" \
  --root "${ROOT}/results_all/s1_ehrshot/batch_0_19" \
  --task Readmission30d \
  --expanded-l0-jsonl "${L0_JSONL}" \
  --query-trace-dir "${QUERY_TRACE_DIR}" \
  --candidate-trace-dir "${CANDIDATE_TRACE_DIR}" \
  --train-roots \
    "${ROOT}/results_all/s1_ehrshot/batch_0_19" \
    "${ROOT}/results_all/s1_ehrshot/batch_20_29" \
    "${ROOT}/results_all/s1_ehrshot/batch_30_39" \
    "${ROOT}/results_all/s1_ehrshot/batch_40_49" \
    "${ROOT}/results_all/s1_ehrshot/batch_50_59" \
  --source-names batch_0_19 batch_20_29 batch_30_39 batch_40_49 batch_50_59 \
  --method "${METHOD}" \
  --out-jsonl "${OUT_ROOT}/top5_trace_evidence.shard_${SHARD_INDEX}of${NUM_SHARDS}.jsonl" \
  --num-shards "${NUM_SHARDS}" \
  --shard-index "${SHARD_INDEX}" \
  --risk-top-k 30 \
  --top-k 5 \
  --top-factor-k 12

echo "Done $(date)"
