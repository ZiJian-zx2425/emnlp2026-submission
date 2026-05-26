#!/bin/bash
#SBATCH --job-name=readm_story_an
#SBATCH --output=/path/to/project/logs/%x_%j.out
#SBATCH --error=/path/to/project/logs/%x_%j.err
#SBATCH --partition=hpg-default
#SBATCH --cpus-per-task=4
#SBATCH --mem=16gb
#SBATCH --time=01:00:00
#SBATCH --account=ACCOUNT_NAME
#SBATCH --qos=QOS_NAME
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-/path/to/workspace/.conda/envs/akienv/bin/python3.13}"
ROOT="/path/to/project"
CODE3="${ROOT}/code/EHR_RAG_upload3"
TRACE_ROOT="${ROOT}/paper/research/analyses/trace"
EXP_ROOT="${TRACE_ROOT}/expanded_0_59_readmission500"
OUT_ROOT="${EXP_ROOT}/storyline_judge_pilot100"
ANALYSIS_DIR="${TRACE_ROOT}/expanded_0_59_readmission100_storyline_judge_analysis"
L0_PILOT="${OUT_ROOT}/baseline_l0_top5_pilot100.jsonl"

cd "${ROOT}"
mkdir -p "${ANALYSIS_DIR}"

for variant in anchor70_story30 anchor50_story50 story_only; do
  cat "${OUT_ROOT}/${variant}"/top5_trace_evidence.shard_*of5.jsonl \
    > "${OUT_ROOT}/${variant}/top5_trace_evidence.jsonl"
done

"${PYTHON_BIN}" "${CODE3}/build_storyline_pilot_baselines.py" \
  --expanded-l0-jsonl "${EXP_ROOT}/l0/expanded_L0_top30.jsonl" \
  --out-jsonl "${L0_PILOT}" \
  --pilot-n 100 \
  --top-k 5

"${PYTHON_BIN}" "${CODE3}/analyze_trace_retrieval_quality.py" \
  --input \
    "${L0_PILOT}" \
    "${EXP_ROOT}/storyline_judge_pilot100/anchor70_story30/top5_trace_evidence.jsonl" \
    "${EXP_ROOT}/storyline_judge_pilot100/anchor50_story50/top5_trace_evidence.jsonl" \
    "${EXP_ROOT}/storyline_judge_pilot100/story_only/top5_trace_evidence.jsonl" \
  --name \
    repLR100_exp0_59_L0_top5 \
    repLR100_storyline_anchor70_story30 \
    repLR100_storyline_anchor50_story50 \
    repLR100_storyline_story_only \
  --out-dir "${ANALYSIS_DIR}" \
  --n-bootstrap 1000

echo "Analysis written to ${ANALYSIS_DIR}"
