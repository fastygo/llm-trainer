# CPU smoke (tiny-random Qwen2, TRL LoRA)

PR CI job `test` uses the stub trainer (`LLMTRAINER_STUB=1`). Job `cpu-smoke` installs
pinned `worker/requirements-train.txt` and runs the real tiny-random Qwen2 cycle
(import → version → SFT → DPO from the SFT adapter → eval → promote → export → bundle).

## Recipe

Pinned in `testdata/recipes/smoke.json` and `trainer.SmokeRecipe()`:

- Base: `hf-internal-testing/tiny-random-Qwen2ForCausalLM`
- Device: CPU, precision FP32
- Method: LoRA r=4, alpha=8, max_steps=3, seq_len=64
- Cost estimate: $0

## Local run

```sh
python3 -m venv worker/.venv
. worker/.venv/bin/activate
pip install -r worker/requirements-train.txt

go build -o llm-trainer ./cmd/llm-trainer
LLMTRAINER_ENV=dev LLMTRAINER_OFFLINE=1 LLMTRAINER_DATA=./data ./llm-trainer install
LLMTRAINER_ENV=dev LLMTRAINER_OFFLINE=1 ./llm-trainer import --file testdata/sample.jsonl --dataset godudy-ds-v0
LLMTRAINER_ENV=dev LLMTRAINER_OFFLINE=1 ./llm-trainer serve

# other terminal: create + approve a smoke run (stub=false), then
unset LLMTRAINER_STUB
PYTHONPATH=worker python3 -m llm_trainer_worker \
  --base-url http://127.0.0.1:8080 --dataset trainer --once --artifacts artifacts
```

Optional GGUF Q8_0 (real conversion, not the marker file):

```sh
export LLAMA_CPP_DIR=/path/to/llama.cpp   # convert_hf_to_gguf.py + llama-quantize
```

## Fixture

Record the worker metrics JSON next to `testdata/fixtures/cpu-smoke.json`.
The checked-in fixture describes the expected shape; fill `recorded` after a local pass.
