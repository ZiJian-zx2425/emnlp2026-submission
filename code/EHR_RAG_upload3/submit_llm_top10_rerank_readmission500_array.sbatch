#!/bin/bash
#SBATCH --job-name=readm_llm_rerank
#SBATCH --output=/path/to/project/logs/%x_%A_%a.out
#SBATCH --error=/path/to/project/logs/%x_%A_%a.err
#SBATCH --partition=hpg-default
#SBATCH --array=0-4
#SBATCH --cpus-per-task=2
#SBATCH --mem=16gb
#SBATCH --time=10:00:00
#SBATCH --account=ACCOUNT_NAME
#SBATCH --qos=QOS_NAME
set -euo pipefail

MODE="${MODE:?Set MODE=attr_only|doc_only|attr_doc_interaction}"
MODEL="${MODEL:-gpt-5.5}"
export CODEX_HOME="${CODEX_HOME:-/path/to/workspace/codex_account2}"
export HOME="${CODEX_HOME}"
PYTHON_BIN="${PYTHON_BIN:-/path/to/workspace/.conda/envs/akienv/bin/python3.13}"
ROOT="/path/to/project"
CODE3="${ROOT}/code/EHR_RAG_upload3"
TRACE_ROOT="${ROOT}/paper/research/analyses/trace"
EXP_ROOT="${TRACE_ROOT}/expanded_0_59_readmission500"
L0_JSONL="${EXP_ROOT}/l0/expanded_L0_top30.jsonl"
QUERY_TRACE_DIR="${TRACE_ROOT}/readmission_repLR500_trace500_B_top30_5shard_clean"
CANDIDATE_TRACE_DIR="${EXP_ROOT}/candidate_traces_top30"
OUT_ROOT="${EXP_ROOT}/llm_top10_rerank/${MODE}"
NUM_SHARDS="${NUM_SHARDS:-5}"
SHARD_INDEX="${SHARD_INDEX:-${SLURM_ARRAY_TASK_ID:-0}}"
mkdir -p "${OUT_ROOT}"
cd "${ROOT}"

source /path/to/workspace/aki_data_processing/codex_cli/activate_codex.sh
NEW_CODEX_BIN=$(ls -d <LOCAL_HOME>/.vscode-server/extensions/openai.chatgpt-*/bin/linux-x86_64/codex 2>/dev/null | sort -V | tail -1)
if [[ -n "${NEW_CODEX_BIN}" ]]; then
  export CODEX_BIN="${NEW_CODEX_BIN}"
fi

echo "===================================================================="
echo "Date:        $(date)"
echo "Host:        $(hostname)"
echo "MODE:        ${MODE}"
echo "MODEL:       ${MODEL}"
echo "SHARD:       ${SHARD_INDEX}/${NUM_SHARDS}"
echo "OUT_ROOT:    ${OUT_ROOT}"
echo "CODEX_BIN:   ${CODEX_BIN:-$(command -v codex || true)}"
echo "===================================================================="

"${PYTHON_BIN}" "${CODE3}/build_llm_top10_rerank_readmission.py" \
  --root "${ROOT}/results_all/s1_ehrshot/batch_0_19" \
  --task Readmission30d \
  --expanded-l0-jsonl "${L0_JSONL}" \
  --query-trace-dir "${QUERY_TRACE_DIR}" \
  --candidate-trace-dir "${CANDIDATE_TRACE_DIR}" \
  --train-roots \
    "${ROOT}/results_all/s1_ehrshot/batch_0_19" \
    "${ROOT}/results_all/s1_ehrshot/batch_20_29" \
    "${ROOT}/results_all/s1_ehrshot/batch_30_39" \
    "${ROOT}/results_all/s1_ehrshot/batch_40_49" \
    "${ROOT}/results_all/s1_ehrshot/batch_50_59" \
  --source-names batch_0_19 batch_20_29 batch_30_39 batch_40_49 batch_50_59 \
  --mode "${MODE}" \
  --out-jsonl "${OUT_ROOT}/top5_trace_evidence.shard_${SHARD_INDEX}of${NUM_SHARDS}.jsonl" \
  --raw-jsonl "${OUT_ROOT}/raw_rerank.shard_${SHARD_INDEX}of${NUM_SHARDS}.jsonl" \
  --num-shards "${NUM_SHARDS}" \
  --shard-index "${SHARD_INDEX}" \
  --candidate-k 10 \
  --top-k 5 \
  --model "${MODEL}" \
  --timeout 240 \
  --delay 0.5

echo "Done $(date)"
