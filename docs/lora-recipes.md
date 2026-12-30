# LoRA recipes and Q8_0 serving

JSON Schema: `contracts/llm-trainer/v1/recipe.schema.json`. Validate with
`llm-trainer validate testdata/recipes/qwen3-1.7b.json` or
`trainer.recipes.validate` (REST = MCP = CLI = UI). Presets:
`trainer.recipes.presets`.

## Contract

Required: `baseModel`, `method` (`lora` or `mnrl`).

LoRA fields: `loraR`, `loraAlpha`, `loraDropout`, `targetModules`
(`attention` | `attention_mlp` | `explicit` + `targetModuleList`),
`useRslora`, `useDora`, `bias`, `epochs` (honored; `maxSteps` optional),
`batchSize`, `gradientAccumulation`, `learningRate`, `lrScheduler`,
`warmupRatio`, `weightDecay`, `maxSeqLen`, `packing`, `seed`, `precision`.

DPO: nested `dpo.beta`, `dpo.lossType`, `dpo.maxPromptLen`.

SFT uses **assistant-only loss** (`assistantOnlyLoss`, default true): prompt
tokens are masked (`labels = -100`); only the assistant completion is trained.

`exportQuant` is **only** `gguf_q8_0`. Q4/Q5 are refused. Bases above 8B total
parameters (including embeddings) are refused as `train_base`.

## Presets

| Id | Status | Notes |
| --- | --- | --- |
| `qwen3-1.7b` | supported | Default GoDudY train_base |
| `gemma-4-e2b` | to-verify | Untested on GPU |
| `gemma-4-e4b` | to-verify | At the 8B cap |
| `lfm2-1.2b` | to-verify | LFM License 1.0 |
| `smoke` | supported | CPU SFT |
| `smoke-embedding` | supported | CPU MNRL on MiniLM-L6 → GGUF Q8_0 |

Presets and VRAM estimates assume **Q8_0** for serving (~1 byte/param).

Generation train keeps the PEFT adapter. Merge + Q8_0 convert run after
owner-approved `trainer.adapters.merge`. See [docs/adapters.md](adapters.md).
Bounded r×LR search: [docs/sweeps.md](sweeps.md).

## Q8_0 eval gate

Adapter and merged eval run on the **Q8_0 GGUF** artifact (not only BF16/FP32).
`q8RegressionThreshold` (default 0.03) is the max allowed drop of Q8_0 mean vs
the FP32/BF16 checkpoint. A larger drop fails the gate.

## Embeddings (same format)

Primary artifact is **GGUF Q8_0 via llama.cpp convert**, served with llama.cpp
embedding mode. ONNX is optional/secondary.

The catalog field `ggufConvert` flags bases `convert_hf_to_gguf.py` supports.
Unsupported bases are refused on the Q8_0 path with a reason.

Retrieval eval (`trainer.eval.retrieval`) encodes the **Q8_0 GGUF** candidate
and records recall/MRR/nDCG vs the base plus the FP32/BF16 vs Q8_0 delta.

Indexing recipes and reindex adapters (pgvector/Qdrant) encode with that same
artifact. Index metadata stores `artifactSha256` + `quant`. Mixing vectors
from different artifacts is refused.

## llama.cpp in CI

`scripts/install-llama-cpp.sh` clones and builds llama.cpp (`llama-quantize`,
`llama-embedding`, `convert_hf_to_gguf.py`) and installs convert Python
deps (`sentencepiece`, `gguf`, `protobuf`; also in `worker/requirements-train.txt`).
It does not install llama.cpp's full convert requirements file (that file
upgrades torch/transformers and breaks the pinned accelerate). CPU smoke
jobs install it.

`scripts/require-llama-cpp.sh` skips a local cycle **only** when llama.cpp is
unavailable, and prints an explicit reason. CI must not skip: it installs first.
