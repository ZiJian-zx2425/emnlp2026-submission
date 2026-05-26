#!/usr/bin/env python3
"""Compatibility wrapper for the benchmark-only vanilla RAG prompt builder."""

from pathlib import Path
import runpy


TARGET = (
    Path(__file__).resolve().parents[1]
    / "EHR_RAG_upload3_benchmark"
    / "vanilla_rag"
    / "prepare_ehrrag_style_baseline_prompts.py"
)

runpy.run_path(str(TARGET), run_name="__main__")
