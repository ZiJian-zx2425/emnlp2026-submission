#!/usr/bin/env bash
#SBATCH --job-name=mort30_2k_docs
#SBATCH --output=/path/to/project/logs/%x_%j.out
#SBATCH --error=/path/to/project/logs/%x_%j.err
#SBATCH --partition=hpg-default
#SBATCH --account=ACCOUNT_NAME
#SBATCH --qos=QOS_NAME
#SBATCH --cpus-per-task=8
#SBATCH --mem=192gb
#SBATCH --time=12:00:00

set -euo pipefail

ROOT="/path/to/project"
PY="/path/to/workspace/.conda/envs/akienv/bin/python3.13"

cd "${ROOT}"
mkdir -p logs final_result/admissionv4_mortality30_test2000_docs

"${PY}" code/EHR_RAG_upload3/build_mortality30_docs_from_readmission2000.py \
  --cohort-case-index "${ROOT}/final_result/admissionv4_readmission_test2000_docs/case_index.jsonl" \
  --data-root "${ROOT}/results_all/s1_ehrshot_admissionv4" \
  --model-path "${ROOT}/paper/research/analyses/admissionv4_mortality_postdischarge_lr_variants/l2_lbfgs_C1/linear_model_arrays.npz" \
  --notes-path /path/to/restricted_data/MIMICIVnotes/physionet.org/files/mimic-iv-note/2.2/note/discharge.csv.gz \
  --out-root "${ROOT}/final_result/admissionv4_mortality30_test2000_docs"
