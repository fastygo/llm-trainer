#!/usr/bin/env bash
# Exit 0 if llama.cpp convert + llama-quantize are present.
# Exit 2 with an explicit skip reason if they are not (CI must install first).
set -euo pipefail
dir="${LLAMA_CPP_DIR:-}"
if [[ -z "$dir" ]]; then
  echo "SKIP: llama.cpp is unavailable (LLAMA_CPP_DIR unset). Install with scripts/install-llama-cpp.sh."
  exit 2
fi
if [[ ! -f "$dir/convert_hf_to_gguf.py" && ! -f "$dir/convert-hf-to-gguf.py" ]]; then
  echo "SKIP: llama.cpp is unavailable (convert script missing under $dir)."
  exit 2
fi
found=""
for cand in "$dir/llama-quantize" "$dir/build/bin/llama-quantize" "$dir/bin/llama-quantize"; do
  if [[ -x "$cand" ]]; then
    found="$cand"
    break
  fi
done
if [[ -z "$found" ]]; then
  echo "SKIP: llama.cpp is unavailable (llama-quantize missing under $dir)."
  exit 2
fi
exit 0
