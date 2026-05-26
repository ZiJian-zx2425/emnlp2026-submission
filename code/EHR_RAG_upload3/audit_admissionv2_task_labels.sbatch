#!/bin/bash
#SBATCH --job-name=admv2_audit
#SBATCH --output=logs/admv2_audit_%j.out
#SBATCH --error=logs/admv2_audit_%j.err
#SBATCH --time=02:00:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=2
#SBATCH --account=ACCOUNT_NAME
#SBATCH --qos=QOS_NAME-b

set -euo pipefail
cd /path/to/project
mkdir -p logs paper/research/analyses/admissionv2_label_audit

python3 code/EHR_RAG_upload3/audit_admissionv2_task_labels.py
