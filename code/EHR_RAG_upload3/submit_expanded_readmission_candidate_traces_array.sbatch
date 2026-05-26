#!/bin/bash
#SBATCH --job-name=readm_exp_tr
#SBATCH --output=/path/to/project/logs/%x_%A_%a.out
#SBATCH --error=/path/to/project/logs/%x_%A_%a.err
#SBATCH --partition=hpg-turin
#SBATCH --array=0-19
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=24gb
#SBATCH --time=08:00:00
#SBATCH --account=ACCOUNT_NAME
#SBATCH --qos=QOS_NAME
set -euo pipefail

export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export PYTHONUNBUFFERED=1

module load conda
conda activate /path/to/workspace/aki_data_processing/conda25

PYTHON_BIN="${PYTHON_BIN:-/path/to/workspace/aki_data_processing/conda25/bin/python}"
ROOT="/path/to/project"
CODE3="${ROOT}/code/EHR_RAG_upload3"
TRACE_ROOT="${ROOT}/paper/research/analyses/trace"
EXP_ROOT="${TRACE_ROOT}/expanded_0_59_readmission500"
L0_JSONL="${EXP_ROOT}/l0/expanded_L0_top30.jsonl"
OUT_DIR="${EXP_ROOT}/candidate_traces_top30"
LR_CACHE="${TRACE_ROOT}/readmission_clmbr_lr_cache/readmission_clmbr_lr_train_cache.npz"
NUM_SHARDS="${NUM_SHARDS:-20}"
SHARD_INDEX="${SHARD_INDEX:-${SLURM_ARRAY_TASK_ID:-0}}"
MONITOR_DIR="${EXP_ROOT}/candidate_trace_resource"
mkdir -p "${OUT_DIR}" "${MONITOR_DIR}"
cd "${ROOT}"

echo "===================================================================="
echo "Date:        $(date)"
echo "Host:        $(hostname)"
echo "Job:         ${SLURM_JOB_NAME:-na} (${SLURM_JOB_ID:-na}) array=${SLURM_ARRAY_TASK_ID:-na}"
echo "L0_JSONL:    ${L0_JSONL}"
echo "OUT_DIR:     ${OUT_DIR}"
echo "SHARD:       ${SHARD_INDEX}/${NUM_SHARDS}"
echo "===================================================================="

if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=timestamp,index,name,memory.used,memory.total,utilization.gpu,utilization.memory,power.draw --format=csv -l 30 \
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

/usr/bin/time -v "${PYTHON_BIN}" "${CODE3}/build_expanded_readmission_candidate_traces.py" \
  --task Readmission30d \
  --expanded-l0-jsonl "${L0_JSONL}" \
  --train-roots \
    "${ROOT}/results_all/s1_ehrshot/batch_0_19" \
    "${ROOT}/results_all/s1_ehrshot/batch_20_29" \
    "${ROOT}/results_all/s1_ehrshot/batch_30_39" \
    "${ROOT}/results_all/s1_ehrshot/batch_40_49" \
    "${ROOT}/results_all/s1_ehrshot/batch_50_59" \
  --source-names batch_0_19 batch_20_29 batch_30_39 batch_40_49 batch_50_59 \
  --lr-cache "${LR_CACHE}" \
  --out-dir "${OUT_DIR}" \
  --top-events-k 20 \
  --profile-top-k 80 \
  --max-token-events 1024 \
  --precision bf16 \
  --num-shards "${NUM_SHARDS}" \
  --shard-index "${SHARD_INDEX}" \
  --device cuda

echo "Done $(date)"
