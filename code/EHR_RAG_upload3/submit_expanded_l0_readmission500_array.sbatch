#!/bin/bash
#SBATCH --job-name=readm_exp_l0
#SBATCH --output=/path/to/project/logs/%x_%A_%a.out
#SBATCH --error=/path/to/project/logs/%x_%A_%a.err
#SBATCH --partition=hpg-default
#SBATCH --array=0-4
#SBATCH --cpus-per-task=4
#SBATCH --mem=48gb
#SBATCH --time=04:00:00
#SBATCH --account=ACCOUNT_NAME
#SBATCH --qos=QOS_NAME
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-/path/to/workspace/.conda/envs/akienv/bin/python3.13}"
ROOT="/path/to/project"
CODE3="${ROOT}/code/EHR_RAG_upload3"
QROOT="${ROOT}/results_all/s1_ehrshot/batch_0_19"
MANIFEST="${QROOT}/_examples/opus_4arm_test100_manifests/sample_manifest_Readmission30d_repLR500.json"
LR_CACHE="${ROOT}/paper/research/analyses/trace/readmission_clmbr_lr_cache/readmission_clmbr_lr_train_cache.npz"
OUT_DIR="${ROOT}/paper/research/analyses/trace/expanded_0_59_readmission500/l0"
NUM_SHARDS="${NUM_SHARDS:-5}"
SHARD_INDEX="${SHARD_INDEX:-${SLURM_ARRAY_TASK_ID:-0}}"
cd "${ROOT}"
mkdir -p "${OUT_DIR}"

"${PYTHON_BIN}" "${CODE3}/build_expanded_l0_logit_retrieval.py" \
  --query-root "${QROOT}" \
  --task Readmission30d \
  --manifest "${MANIFEST}" \
  --train-roots \
    "${ROOT}/results_all/s1_ehrshot/batch_0_19" \
    "${ROOT}/results_all/s1_ehrshot/batch_20_29" \
    "${ROOT}/results_all/s1_ehrshot/batch_30_39" \
    "${ROOT}/results_all/s1_ehrshot/batch_40_49" \
    "${ROOT}/results_all/s1_ehrshot/batch_50_59" \
  --source-names batch_0_19 batch_20_29 batch_30_39 batch_40_49 batch_50_59 \
  --lr-cache "${LR_CACHE}" \
  --out-dir "${OUT_DIR}" \
  --top-k-list 30,50,100 \
  --num-shards "${NUM_SHARDS}" \
  --shard-index "${SHARD_INDEX}"
