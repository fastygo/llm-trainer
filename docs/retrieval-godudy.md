# Building a retrieval dataset for GoDudY

LLM Trainer fine-tunes **open embedding checkpoints**. It never trains from
scratch. The trainer owns training, eval, and release. The production vector
store (pgvector first, Qdrant at large scale) lives on the serving side.
**No vector database is required to train or evaluate.**

## Record shape (`type: retrieval`)

Each JSONL line is `llm-trainer/v1` with:

- `query.text` and `query.generator` (required — synthetic queries count as answers)
- `positives[]` with `text` and optional `sourceId`
- optional `hardNegatives[]`
- the same consent (`llm_training`), anonymization (not `none`), review
  (`approved`), and provenance allow-list as SFT/DPO
- frontier generators (Claude, GPT, Gemini, Grok) are banned, including on
  `query.generator`

Map from Langfuse: `query.text` → `input`, first positive → `expectedOutput`.

See `docs/contract-v1.md` and `docs/adr/ADR-0009-retrieval-record-and-embedding.md`.

## GoDudY sources

1. Passages: YSELF / GoDudY help articles, UX copy, and owner-approved docs.
   Keep `sourceId` stable (doc id + chunk id).
2. Queries: human search logs (anonymized) or synthetic queries from an
   allow-listed generator (`godudy-rag`, GigaChat, Qwen, human_edit).
3. Split: most pairs `train`, a held-out `validation` for early stopping and
   `eval.retrieval`, a human-reviewed `holdout_eval` / `unseen` if you also
   score generation. Do not train on holdout.
4. Mine hard negatives: `trainer.datasets.mine_hard_negatives` (`bm25`, or
   `model` with injected vectors). That publishes a new immutable dataset
   version.

`testdata/retrieval.jsonl` is a small seed (train + validation, near-duplicate
query/positive pairs plus distractors) you can import and extend.

## Recommended base models

Pick an **Apache-2.0 or MIT** checkpoint and fine-tune it (MNRL + optional
Matryoshka dims from the recipe):

| Model | License | Notes |
| --- | --- | --- |
| Qwen3-Embedding-0.6B | Apache-2.0 | Strong multilingual, small enough to iterate |
| BAAI/bge-m3 | MIT | Multi-granularity; good default for mixed languages |
| intfloat/multilingual-e5-small or base | MIT | Use the documented query/passage prefixes |

CPU smoke in CI snapshots **all-MiniLM-L6-v2** (`scripts/make_tiny_bert.py`),
a BERT-family checkpoint llama.cpp `convert_hf_to_gguf.py` supports. It does
not use `prajjwal1/bert-tiny` (BPE pre-tokenizer is not recognized).

## How to pick a winner on our eval

1. Import and publish a retrieval dataset version.
2. `trainer.runs.create` with `type: embedding`, approve, let the worker train.
3. `trainer.eval.retrieval` — the trainer encodes the held-out split with the
   **Q8_0 GGUF** candidate and the recipe base model (in-memory cosine: recall@k,
   MRR@10, nDCG@10). It also records the FP32/BF16 vs Q8_0 delta against
   `recipe.q8RegressionThreshold` (default 0.03). Caller-supplied vectors are
   diagnostic only and cannot promote. The vs-base delta comes from
   `recipe.promoteThreshold` (default 0.01), never from the eval payload.
4. Promote **only** if that trainer-computed eval beats the base on MRR@10
   without regressing recall/nDCG, and the Q8_0 regression is within the
   recipe threshold. Stub embedding runs cannot promote.
5. Export **GGUF Q8_0** (ONNX is optional/secondary). Bundle includes
   `indexing_recipe.json` with `artifactSha256` and `quant`. Owner-approved
   `trainer.models.reindex` pushes pgvector (then Qdrant) using that same
   artifact and refuses mixed hashes — never from CI.

Human-only holdout rules for generation arenas are unchanged.
