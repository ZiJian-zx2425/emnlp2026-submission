#!/usr/bin/env bash
#SBATCH --job-name=readm2k_boot
#SBATCH --partition=hpg-default
#SBATCH --account=ACCOUNT_NAME
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --output=/path/to/project/logs/readm2k_boot_%j.out
#SBATCH --error=/path/to/project/logs/readm2k_boot_%j.err

set -euo pipefail
cd /path/to/project
/path/to/workspace/.conda/envs/akienv/bin/python3.13 code/EHR_RAG_upload3/bootstrap_readmission_2000_selected.py
