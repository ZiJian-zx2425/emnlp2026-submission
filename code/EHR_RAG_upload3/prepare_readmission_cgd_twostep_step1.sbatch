#!/usr/bin/env bash
#SBATCH --job-name=prep_cgd_s1
#SBATCH --output=/path/to/project/logs/%x_%j.out
#SBATCH --error=/path/to/project/logs/%x_%j.err
#SBATCH --partition=hpg-default
#SBATCH --account=ACCOUNT_NAME
#SBATCH --qos=QOS_NAME
#SBATCH --cpus-per-task=4
#SBATCH --mem=48gb
#SBATCH --time=01:00:00
set -euo pipefail

ROOT="/path/to/project"
OUT_ROOT="${OUT_ROOT:-${ROOT}/paper/research/analyses/readmission_cgd_twostep_500}"

cd "${ROOT}"
mkdir -p logs
/path/to/workspace/.conda/envs/akienv/bin/python3.13 \
  code/EHR_RAG_upload3/build_readmission_cgd_twostep_step1_prompts.py \
  --out-root "${OUT_ROOT}" \
  --n-test 500
