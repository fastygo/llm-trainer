# ADR-0011: GGUF Q8_0 is the primary serving artifact (generation and embeddings)

Status: accepted
Date: 2026-12-30

## Context

Small GoDudY models must ship a single serving format. Q4/Q5 were never
presets. Embeddings previously exported ONNX and rejected GGUF because
llama.cpp convert was documented as decoder-LM-only. The owner requires the
same format policy for embeddings: llama.cpp convert to Q8_0, served with
llama.cpp embedding mode. ONNX stays optional.

Eval that only looks at BF16/FP32 can miss a quantization regression. Indexes
built from one checkpoint and queried with another mix vector spaces.

## Decision

1. `exportQuant` is the enum `gguf_q8_0` only. Q4/Q5 are refused.
2. Embedding export defaults to GGUF Q8_0 via `convert_hf_to_gguf.py` +
   `llama-quantize`. ONNX is secondary.
3. Catalog entries set `ggufConvert`. The Q8_0 path is refused when the flag
   is false, with `ggufConvertNote` (or a default llama.cpp reason).
4. Retrieval eval encodes the Q8_0 GGUF artifact. It also encodes the
   FP32/BF16 adapter when present and records MRR/recall/nDCG delta against
   `recipe.q8RegressionThreshold` (default 0.03).
5. Indexing recipes and reindex adapters store `artifactSha256` + `quant` and
   refuse mixing vectors from different artifacts.
6. CI installs llama.cpp. CPU smoke skips the Q8_0 path only when llama.cpp is
   unavailable, with an explicit reason.

## Consequences

- `trainer.exports.create` no longer rejects GGUF for embedding models.
- Stub embedding runs write a GGUF marker (same as SFT), plus optional stub ONNX.
- Promote still requires beating the base on trainer-encoded retrieval; the
  numbers come from the Q8_0 vectors.
