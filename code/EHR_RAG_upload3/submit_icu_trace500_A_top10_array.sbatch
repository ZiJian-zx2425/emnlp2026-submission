#!/bin/bash
#SBATCH --job-name=icu_tr500_A10
#SBATCH --output=/path/to/project/logs/%x_%A_%a.out
#SBATCH --error=/path/to/project/logs/%x_%A_%a.err
#SBATCH --partition=hpg-turin
#SBATCH --array=0-4
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=24gb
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
TRACE_ROOT="/path/to/project/paper/research/analyses/trace"
MANIFEST="${ROOT}/_examples/opus_4arm_test100_manifests/sample_manifest_ICUTransfer_repLR500.json"
OUT_DIR="${TRACE_ROOT}/icu_repLR500_trace500_A_top10_5shard"
LR_CACHE="${LR_CACHE:-${TRACE_ROOT}/icu_clmbr_lr_cache/icu_clmbr_lr_train_cache.npz}"
NUM_SHARDS="${NUM_SHARDS:-5}"
SHARD_INDEX="${SHARD_INDEX:-${SLURM_ARRAY_TASK_ID:-0}}"

if [[ ! -f "${LR_CACHE}" ]]; then
  echo "[error] missing LR cache: ${LR_CACHE}" >&2
  exit 2
fi

/usr/bin/time -v "${PYTHON_BIN}" "${CODE3}/build_readmission_forward_trace.py" \
  --root "${ROOT}" \
  --task ICUTransfer \
  --manifest "${MANIFEST}" \
  --out-dir "${OUT_DIR}" \
  --risk-top-k 30 \
  --candidate-limit 10 \
  --top-events-k 20 \
  --profile-top-k 80 \
  --max-token-events 1024 \
  --precision bf16 \
  --num-shards "${NUM_SHARDS}" \
  --shard-index "${SHARD_INDEX}" \
  --lr-cache "${LR_CACHE}" \
  --device cuda

echo "Done $(date)"
