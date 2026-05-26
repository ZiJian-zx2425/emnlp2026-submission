#!/bin/bash
#SBATCH --job-name=build_4arm_prompts
#SBATCH --output=/path/to/project/logs/%x_%j.out
#SBATCH --error=/path/to/project/logs/%x_%j.err
#SBATCH --partition=hpg-default
#SBATCH --cpus-per-task=4
#SBATCH --mem=48gb
#SBATCH --time=01:30:00
#SBATCH --account=ACCOUNT_NAME
#SBATCH --qos=QOS_NAME
set -euo pipefail

# Build 4-arm prompts (baseline + A_taskcond + B_outbal + C_kbfilter) for ONE task.
# Required env: TASK = Readmission30d | LongLengthOfStay | ICUTransfer

TASK="${TASK:?Set TASK=...}"

PYTHON_BIN="/path/to/workspace/aki_data_processing/emnlp_rag_gemma_qwen35/bin/python"
ROOT="/path/to/project/results_all/s1_ehrshot/batch_0_19"
CODE3="/path/to/project/code/EHR_RAG_upload3"
MANIFEST="${ROOT}/_examples/opus_4arm_test100_manifests/sample_manifest_${TASK}.json"
KB="${ROOT}/${TASK}/feature_importance/v1_doctext/marginal_features_train.json"
INPUT="${ROOT}/${TASK}/dataset_all.jsonl"

echo "===================================================================="
echo "Host:    $(hostname)"
echo "Date:    $(date)"
echo "Job:     ${SLURM_JOB_NAME:-<local>} (${SLURM_JOB_ID:-na})"
echo "TASK:    ${TASK}"
echo "INPUT:   ${INPUT}"
echo "MANIFEST:${MANIFEST}"
echo "===================================================================="

for arm in baseline A_taskcond B_outbal C_kbfilter; do
  outdir="${ROOT}/${TASK}/outcome_claude_opus_${arm}_test100/prompts"
  outfile="${outdir}/prompts_test100.jsonl"
  mkdir -p "$outdir"
  if [[ -s "$outfile" ]]; then
    echo "[skip] $arm already built ($(wc -l < "$outfile") rows)"
    continue
  fi
  KB_ARG=""
  if [[ "$arm" == "C_kbfilter" ]]; then
    KB_ARG="--kb-json ${KB}"
  fi
  echo ""
  echo "=== building arm=${arm} ==="
  "${PYTHON_BIN}" "${CODE3}/build_prompts_4arm.py" \
      --input-jsonl "${INPUT}" \
      --manifest "${MANIFEST}" \
      --arm "${arm}" \
      --out-prompts "${outfile}" \
      ${KB_ARG}
done

echo ""
echo "=== final summary ==="
for arm in baseline A_taskcond B_outbal C_kbfilter; do
  f="${ROOT}/${TASK}/outcome_claude_opus_${arm}_test100/prompts/prompts_test100.jsonl"
  n=$(wc -l < "$f")
  avg=$(awk 'BEGIN{t=0;c=0} {t+=length; c++} END{print (c==0?0:int(t/c))}' "$f")
  echo "  ${arm}: ${n} rows, avg ${avg} chars"
done

echo "✅ Done $(date)"
