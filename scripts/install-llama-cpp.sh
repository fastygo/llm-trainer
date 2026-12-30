#!/usr/bin/env bash
# Install llama.cpp (convert_hf_to_gguf.py + llama-quantize + llama-embedding).
# CI and local CPU smoke use this so GGUF Q8_0 export and embedding encode work.
set -euo pipefail
dest="${LLAMA_CPP_DIR:-}"
if [[ -z "$dest" ]]; then
  dest="${1:-}"
fi
if [[ -z "$dest" ]]; then
  dest="${PWD}/.llama.cpp"
fi
mkdir -p "$(dirname "$dest")"

convert=""
if [[ -f "$dest/convert_hf_to_gguf.py" ]]; then
  convert="$dest/convert_hf_to_gguf.py"
elif [[ -f "$dest/convert-hf-to-gguf.py" ]]; then
  convert="$dest/convert-hf-to-gguf.py"
fi
quantize=""
for cand in "$dest/llama-quantize" "$dest/build/bin/llama-quantize" "$dest/bin/llama-quantize"; do
  if [[ -x "$cand" ]]; then
    quantize="$cand"
    break
  fi
done

install_convert_py() {
  # convert_hf_to_gguf.py needs sentencepiece/gguf/protobuf. Do not
  # `pip install -r llama.cpp/requirements/requirements-convert_hf_to_gguf.txt`:
  # that file currently pins torch 2.11 and transformers 4.57, which break
  # the training stack (torch 2.5.1 + accelerate 1.2.1 →
  # Accelerator.unwrap_model(keep_torch_compile=...)).
  pip install "sentencepiece>=0.2,<0.3" "gguf>=0.10" "protobuf>=4,<6"
}

if [[ -n "$convert" && -n "$quantize" ]]; then
  echo "llama.cpp already at $dest"
  install_convert_py
  echo "LLAMA_CPP_DIR=$dest"
  exit 0
fi

echo "cloning llama.cpp into $dest"
if [[ ! -d "$dest/.git" ]]; then
  git clone --depth 1 https://github.com/ggml-org/llama.cpp.git "$dest"
fi
cmake -S "$dest" -B "$dest/build" -DGGML_NATIVE=OFF -DCMAKE_BUILD_TYPE=Release
# llama-embedding may be named differently on older trees; quantize is required.
set +e
cmake --build "$dest/build" --config Release -j"$(nproc)" --target llama-quantize llama-embedding
build_rc=$?
if [[ $build_rc -ne 0 ]]; then
  cmake --build "$dest/build" --config Release -j"$(nproc)" --target llama-quantize
  build_rc=$?
fi
set -e
if [[ $build_rc -ne 0 ]]; then
  echo "llama.cpp is unavailable (build failed). CPU smoke may skip Q8_0 with this explicit reason." >&2
  exit 1
fi

install_convert_py
echo "LLAMA_CPP_DIR=$dest"
