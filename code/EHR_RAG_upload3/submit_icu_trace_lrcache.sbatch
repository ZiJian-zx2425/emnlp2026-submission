#!/bin/bash
#SBATCH --job-name=icu_trace_lrcache
#SBATCH --output=/path/to/project/logs/%x_%j.out
#SBATCH --error=/path/to/project/logs/%x_%j.err
#SBATCH --partition=hpg-default
#SBATCH --cpus-per-task=4
#SBATCH --mem=64gb
#SBATCH --time=02:00:00
#SBATCH --account=ACCOUNT_NAME
#SBATCH --qos=QOS_NAME
set -euo pipefail

export PYTHONUNBUFFERED=1

module load conda
conda activate /path/to/workspace/aki_data_processing/conda25

PYTHON_BIN="${PYTHON_BIN:-/path/to/workspace/aki_data_processing/conda25/bin/python}"
ROOT="/path/to/project/results_all/s1_ehrshot/batch_0_19"
CODE3="/path/to/project/code/EHR_RAG_upload3"
TRACE_ROOT="/path/to/project/paper/research/analyses/trace"
LR_CACHE="${LR_CACHE:-${TRACE_ROOT}/icu_clmbr_lr_cache/icu_clmbr_lr_train_cache.npz}"
MANIFEST="${ROOT}/_examples/opus_4arm_test100_manifests/chunks/sample_manifest_ICUTransfer_repLR500_chunk_000_099.json"

mkdir -p "${TRACE_ROOT}/icu_clmbr_lr_cache"

/usr/bin/time -v "${PYTHON_BIN}" "${CODE3}/build_readmission_forward_trace.py" \
  --root "${ROOT}" \
  --task ICUTransfer \
  --manifest "${MANIFEST}" \
  --out-dir "${TRACE_ROOT}/icu_clmbr_lr_cache" \
  --risk-top-k 30 \
  --candidate-limit 30 \
  --top-events-k 1 \
  --profile-top-k 1 \
  --max-token-events 1 \
  --precision bf16 \
  --num-shards 100 \
  --shard-index 0 \
  --lr-max-iter 1000 \
  --lr-solver liblinear \
  --lr-cache "${LR_CACHE}" \
  --write-lr-cache \
  --device cpu

echo "Done $(date)"
