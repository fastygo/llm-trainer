# ADR-0006: Eval gates — stub cannot promote

Status: accepted
Date: 2026-12-30

## Context

Milestone 2 scored arenas with a deterministic stub judge and, when no model
outputs were supplied, copied the gold `expected` text. That let a CPU smoke
run promote without a real model or a human label. The owner asked that stub
judges, stub artifacts, and scoring of reference answers never allow promote.

GigaChat keys are not required for this milestone. Human labels on holdout
must be enough to close the loop in CI.

## Decision

1. Holdout cases contribute to an arena only through `trainer.eval.human_score`.
   Unlabelled holdout rows are skipped, not auto-scored.
2. Unseen cases prefer a human label when present. Otherwise the arena generates
   a unique stand-in (never the gold answer) and scores it with the configured
   judge. Using the stub judge on any generated row sets `stubJudge` and the
   arena fails.
3. Promote (and rollback, which re-promotes) requires `summary.passed`, no
   stub judge, and no reference leak. The threshold comes from the run recipe
   (`promoteThreshold`) or the owner; an MCP agent cannot lower it.
4. One promoted model per `channel`. Rollback restores a previously passing
   model and demotes the current head.
5. Export to GGUF Q8_0 fails closed if `llama-quantize` is missing (looked up
   in the llama.cpp root, `build/bin`, and `bin`). Bundles fail if weights are
   missing; weights are streamed, not truncated.
6. Retrieval eval (`trainer.eval.retrieval`) is the embedding arena. The
   trainer encodes the held-out split with the **Q8_0 GGUF** candidate and the
   recipe base checkpoint, and records FP32/BF16 vs Q8_0 metric delta against
   `recipe.q8RegressionThreshold`. Caller-supplied `candidateVectors` /
   `baseVectors` are diagnostic only (`callerVectors`, `passed=false`) and
   never allow promote. A payload `threshold` is ignored for the gate
   (`callerThreshold`); the vs-base delta comes from `recipe.promoteThreshold`
   or `DefaultEmbeddingPromoteDelta`. Stub embedding runs (`recipe.stub`) set
   `stubJudge` and cannot promote. See ADR-0011.

## Consequences

- CI CPU cycle labels holdout and unseen as the owner, then promotes.
- Connecting GigaChat later scores unseen automatically without changing promote.
- Reviewer queue, blind pairwise, and RAG before/after are REST+MCP actions
  (`trainer.eval.reviewer_queue`, `trainer.eval.pairwise`, `trainer.eval.rag_compare`).
