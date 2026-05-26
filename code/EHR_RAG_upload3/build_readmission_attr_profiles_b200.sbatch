#!/bin/bash
#SBATCH --job-name=readm_attr500_b200
#SBATCH --output=/path/to/project/logs/%x_%A_%a.out
#SBATCH --error=/path/to/project/logs/%x_%A_%a.err
#SBATCH --partition=hpg-b200
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=128gb
#SBATCH --time=12:00:00
#SBATCH --account=ACCOUNT_NAME
#SBATCH --qos=QOS_NAME
set -euo pipefail
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

module load conda
conda activate /path/to/workspace/aki_data_processing/conda25

PYTHON_BIN="${PYTHON_BIN:-/path/to/workspace/aki_data_processing/conda25/bin/python}"
CODE3="/path/to/project/code/EHR_RAG_upload3"
ROOT="${ROOT:-/path/to/project/results_all/s1_ehrshot/batch_0_19}"
MANIFEST="${MANIFEST:-${ROOT}/_examples/opus_4arm_test100_manifests/sample_manifest_Readmission30d_repLR500.json}"
OUT_DIR="${OUT_DIR:-/path/to/project/paper/research/analyses/attribution/readmission_repLR500_top100_fullattr}"
RISK_TOP_K="${RISK_TOP_K:-100}"
TOP_EVENTS_K="${TOP_EVENTS_K:-100}"
PROFILE_TOP_K="${PROFILE_TOP_K:-200}"
MAX_TOKEN_EVENTS="${MAX_TOKEN_EVENTS:-0}"
PRECISION="${PRECISION:-fp32}"
NUM_SHARDS="${NUM_SHARDS:-${SLURM_ARRAY_TASK_COUNT:-1}}"
SHARD_INDEX="${SHARD_INDEX:-${SLURM_ARRAY_TASK_ID:-0}}"

echo "===================================================================="
echo "Host:             $(hostname)"
echo "Date:             $(date)"
echo "Job:              ${SLURM_JOB_NAME:-na} (${SLURM_JOB_ID:-na})"
echo "Array task:        ${SLURM_ARRAY_TASK_ID:-na}/${SLURM_ARRAY_TASK_COUNT:-na}"
echo "ROOT:             ${ROOT}"
echo "MANIFEST:         ${MANIFEST}"
echo "OUT_DIR:          ${OUT_DIR}"
echo "RISK_TOP_K:       ${RISK_TOP_K}"
echo "TOP_EVENTS_K:     ${TOP_EVENTS_K}"
echo "PROFILE_TOP_K:    ${PROFILE_TOP_K}"
echo "MAX_TOKEN_EVENTS: ${MAX_TOKEN_EVENTS}"
echo "PRECISION:        ${PRECISION}"
echo "NUM_SHARDS:       ${NUM_SHARDS}"
echo "SHARD_INDEX:      ${SHARD_INDEX}"
echo "===================================================================="

"${PYTHON_BIN}" "${CODE3}/build_readmission_attr_profiles.py" \
  --root "${ROOT}" \
  --task Readmission30d \
  --manifest "${MANIFEST}" \
  --out-dir "${OUT_DIR}" \
  --risk-top-k "${RISK_TOP_K}" \
  --top-events-k "${TOP_EVENTS_K}" \
  --profile-top-k "${PROFILE_TOP_K}" \
  --max-token-events "${MAX_TOKEN_EVENTS}" \
  --precision "${PRECISION}" \
  --num-shards "${NUM_SHARDS}" \
  --shard-index "${SHARD_INDEX}" \
  --device cuda

echo ""
echo "Done $(date)"
