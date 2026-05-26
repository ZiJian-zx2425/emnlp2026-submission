#!/usr/bin/env bash
# Claude Code CLI variant of run_ehrshot_codex_exec_batch.sh.
# Feeds a batch meta-prompt to `claude --print --model sonnet`, which uses its
# own Bash/Read/Write/Edit tools to read the prepared prompts file and append
# one jsonl verdict per row to the raw file.
#
# Args:
#   $1  prompts_jsonl   absolute path produced by run_outcome_codex_proba_short.py prepare
#   $2  raw_jsonl       absolute path to append Claude verdicts to
#
# Same resume semantics as the Codex variant: we count rows already present
# in the raw file and tell Claude exactly which index to start at. Re-invoking
# this script keeps appending until raw row count >= prompts row count.
set -euo pipefail

if [[ $# -ne 2 ]]; then
  echo "Usage: $0 <prompts_jsonl> <raw_jsonl>" >&2
  exit 1
fi

PROMPTS_JSONL="$1"
RAW_JSONL="$2"

mkdir -p "$(dirname "${RAW_JSONL}")"
touch "${RAW_JSONL}"

# Put claude CLI on PATH
export PATH="$HOME/.bun/bin:$PATH"
if ! command -v claude >/dev/null 2>&1; then
  echo "[claude-exec] ERROR: claude CLI not found on PATH." >&2
  echo "              Install: bun add -g @anthropic-ai/claude-code" >&2
  echo "              Then:    node ~/.bun/install/global/node_modules/@anthropic-ai/claude-code/install.cjs" >&2
  exit 2
fi

ROOT="/path/to/project"

# Resume state
N_PROMPTS=$(wc -l < "${PROMPTS_JSONL}")
N_DONE=$(wc -l < "${RAW_JSONL}")
N_REMAINING=$(( N_PROMPTS - N_DONE ))
echo "[claude-exec] prompts=${N_PROMPTS}  already_done=${N_DONE}  remaining=${N_REMAINING}"

if (( N_REMAINING <= 0 )); then
  echo "[claude-exec] nothing to do (raw already has ${N_DONE} / ${N_PROMPTS} rows)."
  exit 0
fi

# Meta-prompt sent to Claude CLI. Kept minimal — same idea as the simplified
# Codex instruction.
PROMPT_FILE="$(mktemp)"
trap 'rm -f "${PROMPT_FILE}"' EXIT
cat > "${PROMPT_FILE}" <<EOF
Batch clinical outcome prediction. Each row in ${PROMPTS_JSONL} already has a
complete user_prompt — run the user_prompt, produce a probability, write one
jsonl line. Do not change anything about the per-patient prompt.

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

# Non-interactive Claude run. Sonnet model, all local file tools allowed,
# permissions auto-accepted so it can Read/Write without prompting.
# We pipe the prompt via stdin to avoid "argv too long" / newline parsing
# issues on multi-line prompts.
cat "${PROMPT_FILE}" | claude \
  --print \
  --model sonnet \
  --add-dir "${ROOT}" \
  --permission-mode bypassPermissions \
  --output-format text \
  --allowedTools "Bash Read Write Edit"

echo "[claude-exec] raw_jsonl row count after run: $(wc -l < "${RAW_JSONL}")"
