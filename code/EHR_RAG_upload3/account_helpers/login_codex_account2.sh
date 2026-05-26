#!/bin/bash
set -euo pipefail

# Login helper for a second isolated Codex account.
# Run this interactively in your terminal, preferably on a compute/interactive node:
#
#   bash /path/to/project/code/EHR_RAG_upload3/account_helpers/login_codex_account2.sh
#
# This keeps the existing <LOCAL_HOME>/.codex account unchanged.

export CODEX_HOME="/path/to/workspace/codex_account2"
export HOME="${CODEX_HOME}"
mkdir -p "${CODEX_HOME}"

source /path/to/workspace/aki_data_processing/codex_cli/activate_codex.sh

echo "Using isolated Codex HOME: ${HOME}"
echo "Starting device-auth login for account2 ..."
codex login --device-auth

echo
echo "Login status:"
codex login status || true
