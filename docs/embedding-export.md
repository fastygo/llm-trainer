# Embedding export

Fine-tuned embedding checkpoints are released as **GGUF Q8_0** produced by
llama.cpp `convert_hf_to_gguf.py` + `llama-quantize`. Serving uses llama.cpp
**embedding mode** (`llama-embedding`). The bundle includes
`indexing_recipe.json` (model id/version, dimension, normalization, pooling,
chunk size/overlap, query and passage prefixes, **artifactSha256**, **quant**)
so the serving side rebuilds its index without guessing.

**ONNX is optional/secondary.** `trainer.exports.create` still accepts
`format: onnx` for embeddings. The primary format is `gguf_q8_0`.

The catalog field `ggufConvert` marks bases llama.cpp conversion supports.
`trainer.exports.create` with `gguf_q8_0` (and `trainer.recipes.validate`)
refuses unsupported bases with that reason.

Retrieval eval runs on the Q8_0 GGUF artifact (recall/MRR/nDCG vs base) and
records the FP32/BF16 vs Q8_0 delta against `recipe.q8RegressionThreshold`.

Reindex (`trainer.models.reindex`) is owner-only and talks to a pgvector or
Qdrant adapter. It must encode with the **same Q8_0 artifact** used for query
serving. Mixing vectors from a different `artifactSha256` / `quant` is
refused. Training and eval never require a vector database; CI uses an
in-memory adapter and fake HTTP servers.

CI installs llama.cpp (`scripts/install-llama-cpp.sh`) and convert extras
(`sentencepiece`, `gguf`, `protobuf`). Local CPU embedding smoke skips only
when llama.cpp is unavailable, with an explicit reason.
