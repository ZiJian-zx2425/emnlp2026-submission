#!/bin/bash
#SBATCH --job-name=readm_l0_retrieval
#SBATCH --output=/path/to/project/logs/%x_%j.out
#SBATCH --error=/path/to/project/logs/%x_%j.err
#SBATCH --partition=hpg-default
#SBATCH --cpus-per-task=4
#SBATCH --mem=16gb
#SBATCH --time=02:00:00
#SBATCH --account=ACCOUNT_NAME
#SBATCH --qos=QOS_NAME
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-/path/to/workspace/.conda/envs/akienv/bin/python3.13}"
CODE3="/path/to/project/code/EHR_RAG_upload3"
ROOT="/path/to/project"
OUT_DIR="${ROOT}/paper/research/analyses/trace/retrieval_quality_readmission_with_l0_slurm"

cd "${ROOT}"
mkdir -p "${OUT_DIR}"

echo "===================================================================="
echo "Date:    $(date)"
echo "Host:    $(hostname)"
echo "OUT_DIR: ${OUT_DIR}"
echo "===================================================================="

"${PYTHON_BIN}" "${CODE3}/analyze_trace_retrieval_quality.py" \
  --input \
    paper/research/analyses/trace/l0_logit_neighbor_readmission/repLR500_L0_top5.jsonl \
    paper/research/analyses/trace/l0_logit_neighbor_readmission/repLR500_L0_top10.jsonl \
    paper/research/analyses/trace/l0_logit_neighbor_readmission/repLR500_L0_top30.jsonl \
    paper/research/analyses/trace/readmission_repLR500_trace500_A_top10_5shard_clean/top5_trace_evidence.jsonl \
    paper/research/analyses/trace/readmission_repLR500_trace500_B_top30_5shard_clean/top5_trace_evidence.jsonl \
    paper/research/analyses/trace/l0_logit_neighbor_readmission/repLR2000_L0_top5.jsonl \
    paper/research/analyses/trace/l0_logit_neighbor_readmission/repLR2000_L0_top10.jsonl \
    paper/research/analyses/trace/l0_logit_neighbor_readmission/repLR2000_L0_top30.jsonl \
    paper/research/analyses/trace/readmission_repLR2000_trace2000_A_top10_10shard/top5_trace_evidence.jsonl \
    paper/research/analyses/trace/readmission_repLR2000_trace2000_B_top30_10shard/top5_trace_evidence.jsonl \
  --name \
    repLR500_L0_top5 \
    repLR500_L0_top10 \
    repLR500_L0_top30 \
    repLR500_A_top10 \
    repLR500_B_top30 \
    repLR2000_L0_top5 \
    repLR2000_L0_top10 \
    repLR2000_L0_top30 \
    repLR2000_A_top10 \
    repLR2000_B_top30 \
  --out-dir "${OUT_DIR}" \
  --n-bootstrap 1000

echo "Done $(date)"
