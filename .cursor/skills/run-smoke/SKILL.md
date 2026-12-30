# Run smoke

Use this skill to verify the install → import → approve → worker loop.

## Stub (default, CI)

```sh
bash scripts/smoke.sh
```

Or the expanded form:

```sh
go build -o llm-trainer ./cmd/llm-trainer
LLMTRAINER_ENV=dev LLMTRAINER_OFFLINE=1 ./llm-trainer install
LLMTRAINER_ENV=dev LLMTRAINER_OFFLINE=1 ./llm-trainer import --file testdata/sample.jsonl --dataset godudy-ds-v0
LLMTRAINER_ENV=dev LLMTRAINER_OFFLINE=1 LLMTRAINER_LISTEN=127.0.0.1:18080 ./llm-trainer serve
# other terminal:
# create + approve via REST, then
LLMTRAINER_STUB=1 PYTHONPATH=worker python3 -m llm_trainer_worker \
  --base-url http://127.0.0.1:18080 --dataset trainer --once
```

Expect: run moves `pending_approval` → `queued` → `running` → `succeeded`, GGUF marker under artifacts.

## Real CPU (local, not PR CI)

See `docs/cpu-smoke.md`. Needs `worker/requirements-train.txt` and network to Hugging Face.
Recipe: `hf-internal-testing/tiny-random-Qwen2ForCausalLM`, FP32, CPU, LoRA r=4, 3 steps.
Record the result against `testdata/fixtures/cpu-smoke.json`.

## Panel

In `LLMTRAINER_ENV=dev`, open `/admin` (login `admin` / `admin@123`) and `/console`.
Confirm skins Sky / Minimal / Grafite, system/light/dark, mobile sheet menu, and the
approve-spend dialog on a pending run.
