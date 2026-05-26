#!/bin/bash
#SBATCH --job-name=readm_caer_an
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
BASE="${ROOT}/paper/research/analyses/trace/caer_retrieval_readmission500"
OUT_DIR="${ROOT}/paper/research/analyses/trace/caer_retrieval_readmission500_analysis"
METHODS=(car entity_car temporal_motif prototype_car intent_car pp_car pp_entity_car pp_temporal_motif)
cd "${ROOT}"
mkdir -p "${OUT_DIR}"

inputs=(
  paper/research/analyses/trace/l0_logit_neighbor_readmission/repLR500_L0_top30.jsonl
  paper/research/analyses/trace/readmission_repLR500_trace500_A_top10_5shard_clean/top5_trace_evidence.jsonl
  paper/research/analyses/trace/readmission_repLR500_trace500_B_top30_5shard_clean/top5_trace_evidence.jsonl
)
names=(repLR500_L0_top30 repLR500_A_top10 repLR500_B_top30)

for m in "${METHODS[@]}"; do
  merged="${BASE}/${m}/top5_trace_evidence.jsonl"
  : > "${merged}"
  for s in 0 1 2 3 4; do
    f="${BASE}/${m}/top5_trace_evidence.shard_${s}of5.jsonl"
    if [[ ! -f "${f}" ]]; then
      echo "[error] missing ${f}" >&2
      exit 2
    fi
    cat "${f}" >> "${merged}"
  done
  echo "[merge] ${m}: $(wc -l < "${merged}") rows"
  inputs+=("${merged}")
  names+=("repLR500_CAER_${m}")
done

"${PYTHON_BIN}" "${CODE3}/analyze_trace_retrieval_quality.py" \
  --input "${inputs[@]}" \
  --name "${names[@]}" \
  --out-dir "${OUT_DIR}" \
  --n-bootstrap 1000

echo "Done $(date)"
