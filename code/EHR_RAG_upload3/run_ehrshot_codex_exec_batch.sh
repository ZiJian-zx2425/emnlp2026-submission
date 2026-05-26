#!/usr/bin/env bash
# Dispatch a prepared prompts jsonl to the Codex CLI session, streaming one
# verdict per line into the raw jsonl. This is the same pattern used by
# Agent_interpret_conformal/Code/agent/run_codex_exec_batch.sh.
#
# Args:
#   $1  prompts_jsonl   absolute path produced by run_outcome_codex_proba_short.py prepare
#   $2  raw_jsonl       absolute path to append Codex verdicts to
#
# Codex will APPEND to $2, so re-running on a different prompts file with the
# same $2 is how you accumulate across chunks.

set -euo pipefail

if [[ $# -ne 2 ]]; then
  echo "Usage: $0 <prompts_jsonl> <raw_jsonl>" >&2
  exit 1
fi

PROMPTS_JSONL="$1"
RAW_JSONL="$2"

mkdir -p "$(dirname "${RAW_JSONL}")"
touch "${RAW_JSONL}"

# Codex CLI environment
source /path/to/workspace/aki_data_processing/codex_cli/activate_codex.sh

# Prefer newer codex bundled with VSCode's OpenAI ChatGPT extension if present.
# The conda-env codex is v0.122.0 which does not support gpt-5.5; the VSCode
# extension keeps a much newer codex on disk (v0.131.0+ supports gpt-5.5).
NEW_CODEX_BIN=$(ls -d <LOCAL_HOME>/.vscode-server/extensions/openai.chatgpt-*/bin/linux-x86_64/codex 2>/dev/null | sort -V | tail -1)
if [[ -x "$NEW_CODEX_BIN" ]]; then
  NEW_CODEX_DIR=$(dirname "$NEW_CODEX_BIN")
  export PATH="$NEW_CODEX_DIR:$PATH"
  echo "[exec] using newer codex: $NEW_CODEX_BIN"
  "$NEW_CODEX_BIN" --version 2>&1 | grep -v WARNING | head -1
fi

ROOT="/path/to/project"

# How many prompts have already been processed? Codex should skip these on
# resume instead of re-doing them.
N_PROMPTS=$(wc -l < "${PROMPTS_JSONL}")
N_DONE=$(wc -l < "${RAW_JSONL}")
N_REMAINING=$(( N_PROMPTS - N_DONE ))
echo "[exec] prompts=${N_PROMPTS}  already_done=${N_DONE}  remaining=${N_REMAINING}"

# Build the adjudicator instruction that Codex CLI itself will execute.
PROMPT_FILE="$(mktemp)"
trap 'rm -f "${PROMPT_FILE}"' EXIT
cat > "${PROMPT_FILE}" <<EOF
Batch clinical outcome prediction. Nothing to change about the per-patient
prompt — each row in ${PROMPTS_JSONL} already has a complete user_prompt.
Just run the user_prompt, produce a probability, write one jsonl line.

Inputs:
  Prompts (read-only): ${PROMPTS_JSONL}      (${N_PROMPTS} rows)
  Raw output (append): ${RAW_JSONL}          (${N_DONE} rows already present)
  Start at line index: ${N_DONE}              (skip the first ${N_DONE} rows)
  Rows to process:     ${N_REMAINING}

For each remaining row, append ONE jsonl line to ${RAW_JSONL} with schema:
{"task":<copy>,"split":<copy>,"index":<copy>,"patient_id":<copy>,
 "encounter_id":<copy>,"gold":<copy>,
 "parsed":{"probability":0.XX},
 "reasoning":"<your brief clinical reasoning — the 4-sentence rationale you used before committing to the probability>",
 "raw_text":"<your full free-form response, i.e. the reasoning text immediately followed by the final JSON>"}

Rules:
- Apply each user_prompt verbatim. The prompt is self-contained. It already
  asks for reasoning before the JSON, so produce the reasoning too — we want
  it recorded.
- "reasoning" and "raw_text" must BOTH be present. reasoning = the prose.
  raw_text = prose + final JSON, as a single string. Do not leave either blank.
- Append one line per row, in order. Do not rewrite earlier lines.
- If a probability cannot be produced, write parsed:null with a short
  reasoning explaining why.
- Do not announce progress, do not summarize, do not split into chunks.
  Keep going until ${RAW_JSONL} has at least ${N_PROMPTS} lines.
EOF

codex exec \
  --full-auto \
  --skip-git-repo-check \
  -C "${ROOT}" \
  -o /tmp/codex_exec_last_message.txt \
  "$(cat "${PROMPT_FILE}")"

echo "raw_jsonl row count after run: $(wc -l < "${RAW_JSONL}")"
