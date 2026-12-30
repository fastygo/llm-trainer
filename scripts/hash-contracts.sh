#!/usr/bin/env bash
# Refresh SHA256SUMS for published llm-trainer/v1 JSON Schema files.
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$root/contracts/llm-trainer/v1"
sha256sum -- *.schema.json | sort -k2 > SHA256SUMS
echo "wrote contracts/llm-trainer/v1/SHA256SUMS"
