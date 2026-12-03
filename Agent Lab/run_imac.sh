#!/bin/bash
# Benchmark a local model (Ollama) on an Agent Lab week, on a Mac.
#
#   bash "Agent Lab/run_imac.sh"                  qwen3:8b, week 7 sheet, k = 1   (smoke run)
#   bash "Agent Lab/run_imac.sh" qwen3:8b 7 3     the reported run: pass^3
#   bash "Agent Lab/run_imac.sh" qwen3:14b 7 3    a larger model, if the Mac has 32 GB or more
#
# Run it from anywhere: it finds the RSE3010 folder from its own location, so the Dropbox path does not matter.
# The record lands in Agent Lab/runs/, which Dropbox syncs back to the other machines.
set -eu

MODEL="${1:-qwen3:8b}"
WEEK="${2:-7}"
K="${3:-1}"
CTX="${CTX:-32768}"                      # context the model is run with; see README, Benchmark a language model
VENV="${VENV:-$HOME/.venvs/rse3010}"     # outside Dropbox, so the environment is not synced
OLLAMA_URL="${OLLAMA_URL:-http://localhost:11434}"

cd "$(dirname "$0")/.."
say() { printf '\n== %s\n' "$*"; }

say "machine"
GB=$(( $(sysctl -n hw.memsize) / 1073741824 ))
echo "$(sw_vers -productName) $(sw_vers -productVersion), $(uname -m), ${GB} GB, $(sysctl -n machdep.cpu.brand_string)"
[ "$(uname -m)" = "arm64" ] || echo "warning: on an Intel Mac Ollama runs the model on the CPU; a run will take hours"
[ "$GB" -ge 16 ] || echo "warning: under 16 GB the model and a ${CTX}-token context may not fit; try CTX=16384"

say "python environment ($VENV)"
if [ ! -x "$VENV/bin/python" ]; then
  PY=$(command -v python3.12 || command -v python3.13 || command -v python3)
  "$PY" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' \
    || { echo "Python 3.10 or later is needed (3.12 from python.org is the tested one)"; exit 1; }
  "$PY" -m venv "$VENV"
fi
"$VENV/bin/python" -m pip install --quiet --upgrade pip
"$VENV/bin/python" -m pip install --quiet "numpy>=1.26" "scipy>=1.11" "pandas>=2.2" "jsonschema>=4.20"
"$VENV/bin/python" -c 'import sys, numpy, scipy, pandas, jsonschema; print("Python", sys.version.split()[0], "with numpy, scipy, pandas, jsonschema")'

say "ollama"
curl -sf "$OLLAMA_URL/api/version" >/dev/null \
  || { echo "Ollama is not running: open the Ollama app (or run  ollama serve  in another window), then run this again"; exit 1; }
echo "Ollama $(curl -s "$OLLAMA_URL/api/version")"
MODELS=$(ollama list 2>/dev/null || true)
if ! printf '%s\n' "$MODELS" | grep -qE "^${MODEL}[[:space:]]"; then
  echo "pulling $MODEL: a download of several GB"
  ollama pull "$MODEL"
fi
# The OpenAI-style endpoint the agent uses cannot set the context per request, and Ollama's default differs
# between versions, so the run uses a derived model with the context fixed. It shares the base model's weights.
RUN_MODEL="$(printf '%s' "$MODEL" | tr ':/' '--')-ctx$(( CTX / 1024 ))k"
MODELFILE="${TMPDIR:-/tmp}/rse3010-${RUN_MODEL}.Modelfile"
printf 'FROM %s\nPARAMETER num_ctx %s\n' "$MODEL" "$CTX" > "$MODELFILE"
ollama create "$RUN_MODEL" -f "$MODELFILE" >/dev/null
echo "running as $RUN_MODEL ($MODEL with num_ctx $CTX)"

say "plumbing check, no model: the reference plans must score 1.00"
"$VENV/bin/python" "Agent Lab/lab.py" bench "$WEEK" --agent scripted --sheet --k 1 | grep -A3 '"overall"'

say "$MODEL on the week $WEEK sheet, $K trial(s) per request"
"$VENV/bin/python" "Agent Lab/lab.py" bench "$WEEK" --agent ollama --model "$RUN_MODEL" --base-url "$OLLAMA_URL/v1" \
  --sheet --k "$K"

say "what Ollama loaded (CONTEXT is the context actually used, PROCESSOR should say GPU)"
ollama ps || true
