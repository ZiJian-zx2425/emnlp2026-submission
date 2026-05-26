#!/bin/bash
set -euo pipefail

export CODEX_HOME="/path/to/workspace/codex_account2"
export HOME="${CODEX_HOME}"

source /path/to/workspace/aki_data_processing/codex_cli/activate_codex.sh
NEW_CODEX_BIN=$(ls -d <LOCAL_HOME>/.vscode-server/extensions/openai.chatgpt-*/bin/linux-x86_64/codex 2>/dev/null | sort -V | tail -1)
if [[ -n "${NEW_CODEX_BIN}" ]]; then
  export PATH="$(dirname "${NEW_CODEX_BIN}"):${PATH}"
  CODEX_BIN="${NEW_CODEX_BIN}"
else
  CODEX_BIN="$(command -v codex)"
fi

echo "Using isolated Codex HOME: ${HOME}"
"${CODEX_BIN}" login status || true
echo
echo "Smoke test:"
"${CODEX_BIN}" exec --full-auto --skip-git-repo-check \
  -C /path/to/project \
  -m gpt-5.5 - <<< "say only OK"
