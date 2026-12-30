# CPU smoke (tiny-random Qwen2, TRL LoRA)

PR CI job `test` uses the stub trainer (`LLMTRAINER_STUB=1`). Job `cpu-smoke` installs
pinned `worker/requirements-train.txt`, writes a tiny random Qwen2 checkpoint locally
(`scripts/make_tiny_qwen2.py`, no Hugging Face Hub), and runs the real cycle
(import → version → SFT → DPO from the SFT adapter → eval → promote → export → bundle).
Set `LLMTRAINER_SMOKE_MODEL` to a local folder to skip Hub; the worker uses that path
for the smoke recipe.

## Recipe

Pinned in `testdata/recipes/smoke.json` and `trainer.SmokeRecipe()`:

- Base: `hf-internal-testing/tiny-random-Qwen2ForCausalLM`
- Device: CPU, precision FP32
- Method: LoRA r=4, alpha=8, max_steps=3, seq_len=64
- Local tiny checkpoint: 256 positions so DPO prompt+response fits; DPO reloads the SFT adapter with `is_trainable=True`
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

Job `cpu-embedding` snapshots `sentence-transformers/all-MiniLM-L6-v2`
(`scripts/make_tiny_bert.py`) — a BERT-family MiniLM that llama.cpp convert
supports. `prajjwal1/bert-tiny` is not used: its tokenizer.json BPE
pre-tokenizer is not recognized.

SFT assistant-only loss does **not** depend on TRL `completion_only_loss`
(absent in pinned TRL 0.13). The worker tokenizes prompt/completion and sets
prompt `labels = -100`.

CI installs llama.cpp (`scripts/install-llama-cpp.sh`) so GGUF Q8_0 conversion
and embedding encode run. Convert also needs Python extras (`sentencepiece`,
`gguf`, `protobuf`) listed in `worker/requirements-train.txt`. The installer
adds those three packages only — not llama.cpp's full convert requirements
file, which currently upgrades torch/transformers past the training pins.
Locally, without `llama-quantize` the worker keeps
the merged checkpoint and does **not** label F16 or a marker as Q8_0. The
embedding CPU cycle skips **only** when llama.cpp is unavailable, with an
explicit reason:

```sh
export LLAMA_CPP_DIR=/path/to/llama.cpp   # convert_hf_to_gguf.py + llama-quantize (also build/bin)
```

Promote needs human labels on holdout (and unseen until GigaChat is connected).
The CPU cycle script records those labels as the owner.

## Fixture

Record the worker metrics JSON next to `testdata/fixtures/cpu-smoke.json`.
The checked-in fixture describes the expected shape; fill `recorded` after a local pass.
