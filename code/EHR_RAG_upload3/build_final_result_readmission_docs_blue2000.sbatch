#!/usr/bin/env bash
#SBATCH --job-name=final_readm_blue2000
#SBATCH --output=/path/to/project/logs/%x_%j.out
#SBATCH --error=/path/to/project/logs/%x_%j.err
#SBATCH --partition=hpg-default
#SBATCH --account=ACCOUNT_NAME
#SBATCH --qos=QOS_NAME
#SBATCH --cpus-per-task=8
#SBATCH --mem=192gb
#SBATCH --time=08:00:00

set -euo pipefail

ROOT=/path/to/project
OUT_ROOT="${ROOT}/final_result/admissionv4_readmission_test2000_docs"
PREFIX_MANIFEST="${ROOT}/final_result/admissionv4_readmission_test500_docs/manifest.json"

cd "${ROOT}"
mkdir -p logs "${OUT_ROOT}"

/usr/bin/python3 \
  code/EHR_RAG_upload3/build_final_result_readmission_docs.py \
  --sample-size 2000 \
  --seed 20260520 \
  --prefix-manifest "${PREFIX_MANIFEST}" \
  --data-root "${ROOT}/results_all/s1_ehrshot_admissionv4" \
  --model-path "${ROOT}/paper/research/analyses/admissionv4_readmission_lr_variants/l2_lbfgs_C1/linear_model_arrays.npz" \
  --notes-path /path/to/restricted_data/MIMICIVnotes/physionet.org/files/mimic-iv-note/2.2/note/discharge.csv.gz \
  --out-root "${OUT_ROOT}" \
  --num-shards 1 \
  --shard-index 0
