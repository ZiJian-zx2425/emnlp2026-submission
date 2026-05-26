#!/bin/bash
#SBATCH --job-name=readm_exp_l0_an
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
ROOT="/path/to/project"
CODE3="${ROOT}/code/EHR_RAG_upload3"
BASE="${ROOT}/paper/research/analyses/trace/expanded_0_59_readmission500/l0"
OUT="${ROOT}/paper/research/analyses/trace/expanded_0_59_readmission500_analysis"
cd "${ROOT}"
mkdir -p "${OUT}"

for k in 30 50 100; do
  merged="${BASE}/expanded_L0_top${k}.jsonl"
  : > "${merged}"
  for s in 0 1 2 3 4; do
    f="${BASE}/expanded_L0_top${k}.shard_${s}of5.jsonl"
    if [[ ! -f "${f}" ]]; then
      echo "[error] missing ${f}" >&2
      exit 2
    fi
    cat "${f}" >> "${merged}"
  done
  echo "[merge] top${k}: $(wc -l < "${merged}")"
done

"${PYTHON_BIN}" "${CODE3}/analyze_trace_retrieval_quality.py" \
  --input \
    paper/research/analyses/trace/l0_logit_neighbor_readmission/repLR500_L0_top30.jsonl \
    "${BASE}/expanded_L0_top30.jsonl" \
    "${BASE}/expanded_L0_top50.jsonl" \
    "${BASE}/expanded_L0_top100.jsonl" \
  --name \
    repLR500_L0_top30_0_19 \
    repLR500_exp0_59_L0_top30 \
    repLR500_exp0_59_L0_top50 \
    repLR500_exp0_59_L0_top100 \
  --out-dir "${OUT}" \
  --n-bootstrap 1000
