# Release check

Use this skill before opening or updating a PR.

```sh
bash scripts/check-english.sh
bash scripts/check-core-pins.sh
go vet ./...
go test ./... -count=1
python3 -m unittest discover -s worker/tests -v
bun install && bun run build:ui
go build -o llm-trainer ./cmd/llm-trainer
```

Then:

1. Dist is committed (`cmd/llm-trainer/dist` includes the core panel, `console.html`, `overlay.js`).
2. README and `docs/adr` match the behavior you shipped.
3. New actions appear in REST (`/api/v1/datasets/trainer/actions/...`) and MCP `tools/list`.
4. No secrets, no `data/`, no Cyrillic.
5. CI workflow still greens without Hugging Face or llama.cpp.

Do not auto-queue runs. Do not fork core-tokens. Frontier provenance tests must still fail closed.
