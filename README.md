# EMNLP 2026 Submission Code

This anonymous repository contains implementation code for the submitted clinical prediction framework and its baselines.

The repository includes:

- dataset construction and cohort-labeling utilities for MIMIC-IV-derived discharge-time prediction tasks;
- retrieval and prompt-construction scripts for similar-patient retrieval;
- baseline implementation scripts and evaluation utilities;
- ablation and audit scripts used for the analyses reported in the paper.

This repository does not include MIMIC-IV data, discharge notes, patient-level outputs, model checkpoints, API keys, or full experiment result files. Users must obtain the required clinical data through the official data-use process and configure local paths before running the scripts.

Most scripts expose paths as command-line arguments or environment variables. Paths shown in example Slurm scripts are anonymized placeholders and should be replaced with local project, data, and output directories.
