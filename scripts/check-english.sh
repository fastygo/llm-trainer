#!/usr/bin/env bash
set -euo pipefail
python3 -c '
import re, sys
from pathlib import Path
cyr = re.compile(r"[\u0400-\u04FF]")
skip = {".git", "node_modules", "data", "artifacts", ".venv", "assets"}
bad = []
for p in Path(".").rglob("*"):
    if any(part in skip for part in p.parts):
        continue
    if not p.is_file():
        continue
    if p.suffix.lower() in {".png", ".woff", ".woff2", ".gguf", ".db"}:
        continue
    text = p.read_text(encoding="utf-8", errors="ignore")
    if cyr.search(text):
        bad.append(str(p))
if bad:
    print("Non-English (Cyrillic) text found in:", bad)
    sys.exit(1)
print("OK: English-only check passed.")
'
