#!/usr/bin/env bash
# Fails when package.json and go.mod pin different fastygo/core commits.
set -euo pipefail
cd "$(dirname "$0")/.."
npm_pin=$(sed -n 's/.*github:fastygo\/core#\([0-9a-f]\{7,40\}\).*/\1/p' package.json | head -1)
go_pin=$(sed -n 's/.*github.com\/fastygo\/core v[0-9.]*-[0-9]*-\([0-9a-f]\{12\}\).*/\1/p' go.mod | head -1)
if [ -z "$npm_pin" ] || [ -z "$go_pin" ]; then
  echo "Could not read the fastygo/core pins (package.json: '$npm_pin', go.mod: '$go_pin')." >&2
  exit 1
fi
short=${npm_pin:0:12}
if [ "$short" != "$go_pin" ]; then
  echo "fastygo/core pins differ: package.json $npm_pin, go.mod $go_pin." >&2
  exit 1
fi
echo "fastygo/core pins match: $go_pin"
