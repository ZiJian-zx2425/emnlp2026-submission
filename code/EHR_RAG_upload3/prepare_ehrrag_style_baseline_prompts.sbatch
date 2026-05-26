#!/bin/bash
# Compatibility wrapper. Benchmark code lives under:
# code/EHR_RAG_upload3_benchmark/vanilla_rag/

ROOT="/path/to/project"
exec sbatch "${ROOT}/code/EHR_RAG_upload3_benchmark/vanilla_rag/prepare_ehrrag_style_baseline_prompts.sbatch"
