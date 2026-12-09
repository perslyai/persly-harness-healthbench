#!/usr/bin/env bash
# Ralph-style loop: give the same fixed instruction to a coding agent again and again; state lives in files.
#
# The run in the paper used Claude Code's built-in /loop command with the same pattern (one fixed instruction,
# re-read at every iteration, state in PROGRESS.md). This script is an equivalent plain-bash runner for reproduction.
#
# Usage: loop/run_loop.sh [max_iterations] [sleep_seconds]
#   Requires the Claude Code CLI (`claude`) on PATH and OPENAI_API_KEY in .env for the evaluation runs.
#   Stop at any time with Ctrl-C, or create the file loop/STOP.
set -euo pipefail
cd "$(dirname "$0")/.."

MAX=${1:-100}
SLEEP=${2:-60}
[ -f loop/PROGRESS.md ] || cp loop/PROGRESS.template.md loop/PROGRESS.md
# Your own API key for the evaluation runs, from .env (git-ignored).
[ -f .env ] && { set -a; . ./.env; set +a; }
: "${OPENAI_API_KEY:?Put your OPENAI_API_KEY in .env (see .env.example)}"

for i in $(seq 1 "$MAX"); do
  [ -f loop/STOP ] && { echo "STOP file found; ending."; break; }
  echo "=== iteration $i  $(date '+%F %T') ==="
  # One fresh agent session per iteration; it reads the instruction and PROGRESS.md, does one step and exits.
  claude -p "$(cat loop/LOOP_PROMPT.md)" \
    --permission-mode acceptEdits \
    --allowedTools "Read,Write,Edit,Bash,Agent" \
    | tee -a "loop/log_$(date +%Y%m%d).txt"
  grep -q "^STATUS: DONE" loop/PROGRESS.md && { echo "Loop reported DONE."; break; }
  sleep "$SLEEP"
done
