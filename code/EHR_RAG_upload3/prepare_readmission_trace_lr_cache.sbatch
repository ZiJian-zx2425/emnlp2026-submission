#!/bin/bash
#SBATCH --job-name=readm_trace_lrcache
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
CODE3="/path/to/project/code/EHR_RAG_upload3"
ROOT="/path/to/project/results_all/s1_ehrshot/batch_0_19"
LR_CACHE="${LR_CACHE:-/path/to/project/paper/research/analyses/trace/readmission_clmbr_lr_cache/readmission_clmbr_lr_train_cache.npz}"

echo "===================================================================="
echo "Host:      $(hostname)"
echo "Date:      $(date)"
echo "Job:       ${SLURM_JOB_NAME:-na} (${SLURM_JOB_ID:-na})"
echo "LR_CACHE:  ${LR_CACHE}"
echo "===================================================================="

/usr/bin/time -v "${PYTHON_BIN}" "${CODE3}/build_readmission_forward_trace.py" \
  --root "${ROOT}" \
  --task Readmission30d \
  --manifest "${ROOT}/_examples/opus_4arm_test100_manifests/chunks/sample_manifest_Readmission30d_repLR500_chunk_000_099.json" \
  --out-dir "/path/to/project/paper/research/analyses/trace/readmission_clmbr_lr_cache" \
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
