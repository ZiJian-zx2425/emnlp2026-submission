#!/bin/bash
#SBATCH --job-name=admv2_one
#SBATCH --output=logs/admv2_one_%x_%j.out
#SBATCH --error=logs/admv2_one_%x_%j.err
#SBATCH --time=01:00:00
#SBATCH --mem=24G
#SBATCH --cpus-per-task=2
#SBATCH --account=ACCOUNT_NAME
#SBATCH --qos=QOS_NAME-b

set -euo pipefail
cd /path/to/project
mkdir -p logs paper/research/analyses/admissionv2_label_audit

TASK="${TASK:?Set TASK=Readmission30d|MortalityNextAdmission|LongLengthOfStay|ICUTransfer}"
python3 code/EHR_RAG_upload3/audit_admissionv2_task_labels.py --tasks "${TASK}"
