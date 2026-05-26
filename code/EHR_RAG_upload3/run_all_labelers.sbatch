#!/bin/bash
#SBATCH --job-name=labelers_run
#SBATCH --partition=hpg-turin
#SBATCH --cpus-per-task=16
#SBATCH --mem=128gb
#SBATCH --time=24:00:00
#SBATCH --output=/path/to/project/logs/%x_%j.out
#SBATCH --error=/path/to/project/logs/%x_%j.err

set -euo pipefail

module load conda
conda activate /path/to/workspace/aki_data_processing/conda25

PYTHON_BIN="${PYTHON_BIN:-/path/to/workspace/aki_data_processing/conda25/bin/python}"
CODE_ROOT="/path/to/project/code/EHR_RAG_upload3"
DATA_DIR="${DATA_DIR:-/path/to/project/data}"
MIMIC_DIR="${MIMIC_DIR:-/path/to/workspace/mimicIV/mimiciv/1.0}"
CODE_METADATA_PATH="${CODE_METADATA_PATH:-/path/to/workspace/mimicIV/mimiciv22output/metadata/code_all_forall.parquet}"
MAX_SHARDS="${MAX_SHARDS:-}"
OUTPUT_DIR="${OUTPUT_DIR:-/path/to/project/experiments/labelers/run_001}"

mkdir -p "$OUTPUT_DIR"

CMD=(
  "${PYTHON_BIN}" "$CODE_ROOT/run_all_labelers.py"
  --data-dir "$DATA_DIR"
  --mimic-dir "$MIMIC_DIR"
  --code-metadata-path "$CODE_METADATA_PATH"
  --output-dir "$OUTPUT_DIR"
)

if [[ -n "$MAX_SHARDS" ]]; then
  CMD+=(--max-shards "$MAX_SHARDS")
fi

"${CMD[@]}"
