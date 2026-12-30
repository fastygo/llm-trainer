# LLM Trainer worker

Python process that claims `queued` runs from the Go host, trains SFT then DPO
with Hugging Face TRL (LoRA) or sentence-transformers MNRL, and exports GGUF Q8_0
(llama.cpp convert; embeddings use llama.cpp embedding mode). ONNX is optional.

It talks only to the public REST API (`/api/v1/.../actions/trainer.runs.*`).
It does not import Go packages and does not write the store itself.

## CPU smoke (no GPU)

The smoke recipe uses `HuggingFaceTB/SmolLM2-135M-Instruct`
(revision `12fd25f77366fa6b3b4b768ec3050bf629380bac`),
FP32, CPU, LoRA r=4, 3 steps. A real pass needs `requirements-train.txt` and
Hugging Face access. Tests and the default quickstart use the stub trainer:

```sh
LLMTRAINER_STUB=1 PYTHONPATH=worker python3 -m llm_trainer_worker \
  --base-url http://127.0.0.1:8080 --dataset trainer --once
```

Outside the local lab the worker sends `Authorization: Bearer` from `--token` or
`LLMTRAINER_WORKER_TOKEN`. An empty train split fails the run; there is no dummy
`hi` / `hello` fallback.

The stub writes a GGUF-magic marker file under `artifacts/<runId>/model.gguf`
(including embedding runs) and reports `succeeded`. It does not download weights.

A real CPU pass (SmolLM2-135M-Instruct, TRL LoRA → GGUF Q8_0) is documented in `docs/cpu-smoke.md`.
PR CI job `cpu-smoke` installs the pinned extras in `requirements-train.txt` and runs
`scripts/cpu-cycle.sh` (SFT, DPO from the SFT adapter, eval, promote, export, bundle).

Claim takes an exclusive lease (`leaseToken`, `leaseUntil`). Two workers cannot hold
the same run. Report sends `workerId` so a stolen lease cannot be finished by the loser.

## Real training

```sh
pip install -r worker/requirements-train.txt
# includes sentencepiece, gguf, protobuf for convert_hf_to_gguf.py
export LLAMA_CPP_DIR=/path/to/llama.cpp   # convert + llama-quantize Q8_0
PYTHONPATH=worker python3 -m llm_trainer_worker --once
```

Later train_base targets (not the smoke recipe, no GPU in CI): Qwen3-1.7B,
Gemma 4 E2B/E4B, Gemma 3 4B, Liquid LFM. Medium models (Mistral Nemo 12B,
Gemma 4 12B / 26B-A4B / 31B, Mistral Large 3) are generator/judge/example_synth
only — see `docs/base-models.md`.
