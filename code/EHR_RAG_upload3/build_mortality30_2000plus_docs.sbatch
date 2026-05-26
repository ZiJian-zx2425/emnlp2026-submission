#!/usr/bin/env bash
#SBATCH --job-name=mort30_2kplus_docs
#SBATCH --output=/path/to/project/logs/%x_%j.out
#SBATCH --error=/path/to/project/logs/%x_%j.err
#SBATCH --partition=hpg-default
#SBATCH --account=ACCOUNT_NAME
#SBATCH --qos=QOS_NAME
#SBATCH --cpus-per-task=8
#SBATCH --mem=40gb
#SBATCH --time=12:00:00

set -euo pipefail

ROOT="/path/to/project"
PY="/path/to/workspace/.conda/envs/akienv/bin/python3.13"
OUT_ROOT="${ROOT}/final_result/admissionv4_mortality30_2000plus_docs"
SELECTION="${OUT_ROOT}/sample_selection_manifest.json"
PREFIX="${ROOT}/final_result/admissionv4_mortality30_test500_docs/manifest.json"

cd "${ROOT}"
mkdir -p logs "${OUT_ROOT}"

if [[ ! -s "${SELECTION}" ]]; then
  "${PY}" code/EHR_RAG_upload3/select_mortality30_2000plus_sample.py \
    --data-root "${ROOT}/results_all/s1_ehrshot_admissionv4" \
    --prefix-manifest "${PREFIX}" \
    --out-root "${OUT_ROOT}" \
    --sample-size 2000 \
    --n-resamples 20 \
    --base-seed 2026052100
fi

SEED="$("${PY}" -c 'import json,sys; print(json.load(open(sys.argv[1]))["selected_seed"])' "${SELECTION}")"

"${PY}" code/EHR_RAG_upload3/build_final_result_readmission_docs.py \
  --task MortalityNextAdmission \
  --sample-size 2000 \
  --seed "${SEED}" \
  --prefix-manifest "${PREFIX}" \
  --data-root "${ROOT}/results_all/s1_ehrshot_admissionv4" \
  --model-path "${ROOT}/paper/research/analyses/admissionv4_mortality_postdischarge_lr_variants/l2_lbfgs_C1/linear_model_arrays.npz" \
  --notes-path /path/to/restricted_data/MIMICIVnotes/physionet.org/files/mimic-iv-note/2.2/note/discharge.csv.gz \
  --out-root "${OUT_ROOT}"
