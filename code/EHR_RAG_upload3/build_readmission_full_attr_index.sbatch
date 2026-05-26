#!/bin/bash
#SBATCH --job-name=readm_full_attr
#SBATCH --output=/path/to/project/logs/%x_%A_%a.out
#SBATCH --error=/path/to/project/logs/%x_%A_%a.err
#SBATCH --partition=hpg-turin
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=64gb
#SBATCH --time=24:00:00
#SBATCH --account=ACCOUNT_NAME
#SBATCH --qos=QOS_NAME
set -euo pipefail
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

module load conda
conda activate /path/to/workspace/aki_data_processing/conda25

PYTHON_BIN="${PYTHON_BIN:-/path/to/workspace/aki_data_processing/conda25/bin/python}"
CODE3="/path/to/project/code/EHR_RAG_upload3"
ROOT="${ROOT:-/path/to/project/results_all/s1_ehrshot/batch_0_19}"
OUT_DIR="${OUT_DIR:-/path/to/project/paper/research/analyses/attribution/readmission_batch_0_19_full_bf16}"
TARGET_SPLITS="${TARGET_SPLITS:-train,test}"
TOP_EVENTS_K="${TOP_EVENTS_K:-100}"
PROFILE_TOP_K="${PROFILE_TOP_K:-200}"
MAX_TOKEN_EVENTS="${MAX_TOKEN_EVENTS:-0}"
PRECISION="${PRECISION:-bf16}"
NUM_SHARDS="${NUM_SHARDS:-${SLURM_ARRAY_TASK_COUNT:-1}}"
SHARD_INDEX="${SHARD_INDEX:-${SLURM_ARRAY_TASK_ID:-0}}"

echo "===================================================================="
echo "Host:             $(hostname)"
echo "Date:             $(date)"
echo "Job:              ${SLURM_JOB_NAME:-na} (${SLURM_JOB_ID:-na})"
echo "Array task:        ${SLURM_ARRAY_TASK_ID:-na}/${SLURM_ARRAY_TASK_COUNT:-na}"
echo "ROOT:             ${ROOT}"
echo "OUT_DIR:          ${OUT_DIR}"
echo "TARGET_SPLITS:    ${TARGET_SPLITS}"
echo "TOP_EVENTS_K:     ${TOP_EVENTS_K}"
echo "PROFILE_TOP_K:    ${PROFILE_TOP_K}"
echo "MAX_TOKEN_EVENTS: ${MAX_TOKEN_EVENTS}"
echo "PRECISION:        ${PRECISION}"
echo "NUM_SHARDS:       ${NUM_SHARDS}"
echo "SHARD_INDEX:      ${SHARD_INDEX}"
echo "===================================================================="

"${PYTHON_BIN}" "${CODE3}/build_readmission_full_attr_index.py" \
  --root "${ROOT}" \
  --task Readmission30d \
  --out-dir "${OUT_DIR}" \
  --target-splits "${TARGET_SPLITS}" \
  --top-events-k "${TOP_EVENTS_K}" \
  --profile-top-k "${PROFILE_TOP_K}" \
  --max-token-events "${MAX_TOKEN_EVENTS}" \
  --precision "${PRECISION}" \
  --num-shards "${NUM_SHARDS}" \
  --shard-index "${SHARD_INDEX}" \
  --device cuda

echo ""
echo "Done $(date)"
