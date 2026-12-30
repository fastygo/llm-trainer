#!/usr/bin/env bash
# Fail if Cyrillic appears outside UI locale files.
# Developer-facing surfaces (code, docs, API, MCP, CLI) are English only.
set -euo pipefail
python3 -c '
import re, sys
from pathlib import Path
cyr = re.compile(r"[\u0400-\u04FF]")
skip_dirs = {".git", "node_modules", "data", "artifacts", ".venv", "assets"}
locale_ok = lambda p: "locales" in p.parts and p.suffix.lower() == ".json"
bad = []
for p in Path(".").rglob("*"):
    if any(part in skip_dirs for part in p.parts):
        continue
    if not p.is_file():
        continue
    if locale_ok(p):
        continue
    if p.suffix.lower() in {".png", ".woff", ".woff2", ".gguf", ".db"}:
        continue
    text = p.read_text(encoding="utf-8", errors="ignore")
    if cyr.search(text):
        bad.append(str(p))
if bad:
    print("Non-English (Cyrillic) text found outside UI locale files:", bad)
    sys.exit(1)
print("OK: English-only check passed (Russian allowed only in **/locales/*.json).")
'
