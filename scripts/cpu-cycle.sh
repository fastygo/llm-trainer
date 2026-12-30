#!/usr/bin/env bash
# Real SmolLM2-135M-Instruct CPU cycle: import, version, SFT, DPO, eval, promote, export, bundle.
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$root"
export LLMTRAINER_ENV=dev
export LLMTRAINER_OFFLINE=1
export LLMTRAINER_DATA="${LLMTRAINER_DATA:-$root/data}"
export LLMTRAINER_LISTEN="${LLMTRAINER_LISTEN:-127.0.0.1:18080}"
unset LLMTRAINER_STUB

if ! bash "$root/scripts/require-llama-cpp.sh"; then
  rc=$?
  if [[ $rc -eq 2 ]]; then
    echo "cpu cycle continues without GGUF Q8_0 convert: llama.cpp is unavailable (CI must install it via scripts/install-llama-cpp.sh)"
  else
    exit $rc
  fi
fi

go build -o llm-trainer ./cmd/llm-trainer
./llm-trainer install
./llm-trainer import --file testdata/sample.jsonl --dataset godudy-ds-v0

./llm-trainer serve &
pid=$!
trap 'kill $pid 2>/dev/null || true' EXIT
for i in $(seq 1 40); do
  if curl -fsS -o /dev/null "http://127.0.0.1:${LLMTRAINER_LISTEN##*:}/healthz" 2>/dev/null; then
    break
  fi
  sleep 0.25
done
export LLMTRAINER_BASE="http://127.0.0.1:${LLMTRAINER_LISTEN##*:}"
python3 "$root/scripts/cpu_cycle.py"
echo "cpu cycle ok"
