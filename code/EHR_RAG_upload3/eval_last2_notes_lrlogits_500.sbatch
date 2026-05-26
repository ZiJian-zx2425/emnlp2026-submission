#!/usr/bin/env bash
#SBATCH --job-name=eval_l2note
#SBATCH --output=/path/to/project/logs/%x_%j.out
#SBATCH --error=/path/to/project/logs/%x_%j.err
#SBATCH --partition=hpg-default
#SBATCH --account=ACCOUNT_NAME
#SBATCH --qos=QOS_NAME
#SBATCH --cpus-per-task=2
#SBATCH --mem=8gb
#SBATCH --time=00:20:00

set -euo pipefail
cd /path/to/project
mkdir -p logs

OUT_ROOT="${OUT_ROOT:-paper/research/analyses/last2_readmission_notesrag_lrlogits_500_gpt55}"

/path/to/workspace/.conda/envs/akienv/bin/python3.13 \
  code/EHR_RAG_upload3/eval_last2_notes_lrlogits.py \
  --root "${OUT_ROOT}"
