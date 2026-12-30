# CPU smoke (SmolLM2-135M-Instruct, TRL LoRA)

PR CI job `test` uses the stub trainer (`LLMTRAINER_STUB=1`). Job `cpu-smoke` installs
pinned `worker/requirements-train.txt`, snapshots `HuggingFaceTB/SmolLM2-135M-Instruct`
at revision `12fd25f77366fa6b3b4b768ec3050bf629380bac`
(`scripts/snapshot_smoke_smollm.py`), and runs the real cycle
(import → version → SFT → DPO from the SFT adapter → eval → promote → export → bundle)
including llama.cpp `convert_hf_to_gguf.py` + `llama-quantize` Q8_0.

`hf-internal-testing/tiny-random-Qwen2ForCausalLM` is not used: it has no
`tokenizer.model` and its BPE pre-tokenizer is unknown to llama.cpp.

Set `LLMTRAINER_SMOKE_MODEL` to a local folder to skip Hub; the worker uses that path
for the smoke recipe.

## Recipe

Pinned in `testdata/recipes/smoke.json` and `trainer.SmokeRecipe()`:

- Base: `HuggingFaceTB/SmolLM2-135M-Instruct` @ `12fd25f77366fa6b3b4b768ec3050bf629380bac`
- Device: CPU, precision FP32
- Method: LoRA r=4, alpha=8, max_steps=3, seq_len=64
- Sequences are truncated to `min(maxSeqLen, max_position_embeddings)` at tokenize time.
  The saved tokenizer keeps its original `model_max_length` so convert can probe BPE.
- DPO reloads the SFT adapter with `is_trainable=True`
- Cost estimate: $0

## Local run

```sh
python3 -m venv worker/.venv
. worker/.venv/bin/activate
pip install -r worker/requirements-train.txt
python3 scripts/snapshot_smoke_smollm.py --out /tmp/smollm2

go build -o llm-trainer ./cmd/llm-trainer
LLMTRAINER_ENV=dev LLMTRAINER_OFFLINE=1 LLMTRAINER_DATA=./data ./llm-trainer install
LLMTRAINER_ENV=dev LLMTRAINER_OFFLINE=1 ./llm-trainer import --file testdata/sample.jsonl --dataset godudy-ds-v0
LLMTRAINER_ENV=dev LLMTRAINER_OFFLINE=1 ./llm-trainer serve

# other terminal: create + approve a smoke run (stub=false), then
unset LLMTRAINER_STUB
LLMTRAINER_SMOKE_MODEL=/tmp/smollm2 PYTHONPATH=worker python3 -m llm_trainer_worker \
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
