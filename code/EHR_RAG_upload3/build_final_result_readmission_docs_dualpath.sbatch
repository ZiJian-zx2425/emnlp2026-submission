#!/usr/bin/env bash
#SBATCH --job-name=final_readm_dual
#SBATCH --output=/path/to/project/logs/%x_%A_%a.out
#SBATCH --error=/path/to/project/logs/%x_%A_%a.err
#SBATCH --partition=hpg-default
#SBATCH --account=ACCOUNT_NAME
#SBATCH --qos=QOS_NAME
#SBATCH --cpus-per-task=8
#SBATCH --mem=192gb
#SBATCH --time=08:00:00
#SBATCH --array=0-3%2

set -euo pipefail

case "${SLURM_ARRAY_TASK_ID}" in
  0)
    ROOT="/path/to/project"
    NOTES="/path/to/restricted_data/MIMICIVnotes/physionet.org/files/mimic-iv-note/2.2/note/discharge.csv.gz"
    SAMPLE_SIZE=10
    OUT_NAME="admissionv4_readmission_test50_docs_blue"
    ;;
  1)
    ROOT="/path/to/project"
    NOTES="/path/to/restricted_data/MIMICIVnotes/physionet.org/files/mimic-iv-note/2.2/note/discharge.csv.gz"
    SAMPLE_SIZE=500
    OUT_NAME="admissionv4_readmission_test500_docs_blue"
    ;;
  2)
    ROOT="/path/to/project"
    NOTES="/path/to/restricted_data/MIMICIVnotes/physionet.org/files/mimic-iv-note/2.2/note/discharge.csv.gz"
    SAMPLE_SIZE=10
    OUT_NAME="admissionv4_readmission_test50_docs_lustre"
    ;;
  3)
    ROOT="/path/to/project"
    NOTES="/path/to/restricted_data/MIMICIVnotes/physionet.org/files/mimic-iv-note/2.2/note/discharge.csv.gz"
    SAMPLE_SIZE=500
    OUT_NAME="admissionv4_readmission_test500_docs_lustre"
    ;;
  *)
    echo "Unexpected SLURM_ARRAY_TASK_ID=${SLURM_ARRAY_TASK_ID}" >&2
    exit 2
    ;;
esac

cd "${ROOT}"
mkdir -p logs "final_result/${OUT_NAME}/documents"

/usr/bin/python3 \
  code/EHR_RAG_upload3/build_final_result_readmission_docs.py \
  --sample-size "${SAMPLE_SIZE}" \
  --seed 20260520 \
  --data-root "${ROOT}/results_all/s1_ehrshot_admissionv4" \
  --model-path "${ROOT}/paper/research/analyses/admissionv4_readmission_lr_variants/l2_lbfgs_C1/linear_model_arrays.npz" \
  --notes-path "${NOTES}" \
  --out-root "${ROOT}/final_result/${OUT_NAME}" \
  --num-shards 1 \
  --shard-index 0
