#!/bin/bash
#SBATCH --job-name=rep500_lr_sig
#SBATCH --output=/path/to/project/logs/%x_%j.out
#SBATCH --error=/path/to/project/logs/%x_%j.err
#SBATCH --partition=hpg-default
#SBATCH --cpus-per-task=4
#SBATCH --mem=64gb
#SBATCH --time=01:30:00
#SBATCH --account=ACCOUNT_NAME
#SBATCH --qos=QOS_NAME
set -euo pipefail
PY=/path/to/workspace/aki_data_processing/emnlp_rag_gemma_qwen35/bin/python
$PY /path/to/project/code/EHR_RAG_upload3/compare_repLR500_vs_clmbr_lr.py
