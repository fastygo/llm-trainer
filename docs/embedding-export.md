# Embedding export

Fine-tuned embedding checkpoints are released as **ONNX** plus the
sentence-transformers directory. The bundle also includes
`indexing_recipe.json` (model id/version, dimension, normalization,
pooling, chunk size/overlap, query and passage prefixes) so the serving
side can rebuild its index without guessing.

**GGUF is not supported for embedding models.** llama.cpp conversion
covers decoder LMs used for SFT/DPO (`gguf_q8_0`). BERT / GTE / BGE /
Qwen3-Embedding graphs are served as ONNX (or the saved ST modules).
`trainer.exports.create` rejects `format: gguf_q8_0` on embedding runs.

Reindex (`trainer.models.reindex`) is owner-only and talks to a pgvector
or Qdrant adapter. Training and eval never require a vector database;
CI uses an in-memory adapter and fake HTTP servers.
