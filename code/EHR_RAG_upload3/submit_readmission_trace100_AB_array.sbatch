#!/bin/bash
#SBATCH --job-name=readm_trace100_AB
#SBATCH --output=/path/to/project/logs/%x_%A_%a.out
#SBATCH --error=/path/to/project/logs/%x_%A_%a.err
#SBATCH --partition=hpg-turin
#SBATCH --array=0-9
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=48gb
#SBATCH --time=06:00:00
#SBATCH --account=ACCOUNT_NAME
#SBATCH --qos=QOS_NAME
set -euo pipefail

export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export PYTHONUNBUFFERED=1

module load conda
conda activate /path/to/workspace/aki_data_processing/conda25

PYTHON_BIN="${PYTHON_BIN:-/path/to/workspace/aki_data_processing/conda25/bin/python}"
CODE3="/path/to/project/code/EHR_RAG_upload3"
ROOT="/path/to/project/results_all/s1_ehrshot/batch_0_19"
MANIFEST="${ROOT}/_examples/opus_4arm_test100_manifests/chunks/sample_manifest_Readmission30d_repLR500_chunk_000_099.json"
TRACE_ROOT="/path/to/project/paper/research/analyses/trace"
OUT_DIR="${TRACE_ROOT}/readmission_repLR500_trace100_top30_AB"
LR_CACHE="${LR_CACHE:-${TRACE_ROOT}/readmission_clmbr_lr_cache/readmission_clmbr_lr_train_cache.npz}"
MONITOR_DIR="${TRACE_ROOT}/readmission_trace100_AB_resource"
mkdir -p "${MONITOR_DIR}"

NUM_SHARDS="${NUM_SHARDS:-10}"
SHARD_INDEX="${SHARD_INDEX:-${SLURM_ARRAY_TASK_ID:-0}}"

echo "===================================================================="
echo "Host:        $(hostname)"
echo "Date:        $(date)"
echo "Job:         ${SLURM_JOB_NAME:-na} (${SLURM_JOB_ID:-na}) array=${SLURM_ARRAY_TASK_ID:-na}"
echo "Partition:   ${SLURM_JOB_PARTITION:-na}"
echo "CPUs:        ${SLURM_CPUS_PER_TASK:-na}"
echo "Mem alloc:   ${SLURM_MEM_PER_NODE:-na} MB"
echo "GPU alloc:   ${CUDA_VISIBLE_DEVICES:-na}"
echo "Manifest:    ${MANIFEST}"
echo "OUT_DIR:     ${OUT_DIR}"
echo "LR_CACHE:    ${LR_CACHE}"
echo "NUM_SHARDS:  ${NUM_SHARDS}"
echo "SHARD_INDEX: ${SHARD_INDEX}"
echo "===================================================================="

if [[ ! -f "${LR_CACHE}" ]]; then
  echo "[error] missing LR cache: ${LR_CACHE}" >&2
  exit 2
fi

if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=timestamp,index,name,memory.used,memory.total,utilization.gpu,utilization.memory,power.draw --format=csv -l 10 \
    > "${MONITOR_DIR}/nvidia_smi_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID:-0}.csv" &
  MON_PID=$!
else
  MON_PID=""
fi

cleanup() {
  if [[ -n "${MON_PID:-}" ]]; then
    kill "${MON_PID}" >/dev/null 2>&1 || true
  fi
}
trap cleanup EXIT

/usr/bin/time -v "${PYTHON_BIN}" "${CODE3}/build_readmission_forward_trace.py" \
  --root "${ROOT}" \
  --task Readmission30d \
  --manifest "${MANIFEST}" \
  --out-dir "${OUT_DIR}" \
  --risk-top-k 30 \
  --candidate-limit 30 \
  --top-events-k 20 \
  --profile-top-k 80 \
  --max-token-events 1024 \
  --precision bf16 \
  --num-shards "${NUM_SHARDS}" \
  --shard-index "${SHARD_INDEX}" \
  --lr-cache "${LR_CACHE}" \
  --device cuda

echo "Done $(date)"
