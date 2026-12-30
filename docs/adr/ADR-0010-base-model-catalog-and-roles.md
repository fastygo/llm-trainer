# ADR-0010: Base-model catalog, 8B cap, and roles

Status: accepted
Date: 2026-12-30

## Context

GoDudY needs an explicit list of Hugging Face bases, licenses, and what each
checkpoint may be used for. Fine-tuning a 12B+ model on the owner Mac mini
class hardware is out of scope. Autonomous mode (`recipe.generator` /
`recipe.judge`, ADR-0008) must not accept an arbitrary HF id.

## Decision

1. `pkg/basemodel` is the single source of truth. `trainer.models.bases`
   exposes it on REST, MCP, CLI, and UI.
2. Roles are `{train_base, generator, judge, example_synth}`.
3. Small models (≤8B total parameters, including embeddings) have `train_base`.
   Medium/large models (>8B) have `generator` + `judge` + `example_synth` only.
4. `trainer.runs.create` refuses a `recipe.baseModel` that is denylisted,
   unknown, over 8B, or missing `train_base`.
5. `recipe.generator` and `recipe.judge` (and eval suite `judge`) accept
   ADR-0008 specials (`self`, `human`, `gigachat`, `stub` for judge) or a
   catalog entry with the matching role.
6. Russian Nemo fine-tunes (Vikhr, Saiga, merges) are denylisted: GPT-4-Turbo
   answers and Claude Sonnet labels.

## Consequences

- Mistral Nemo 12B, Gemma 4 12B / 26B-A4B / 31B, and Mistral Large 3 are
  arena/generator/judge candidates, never train bases.
- Gemma 4 E2B/E4B are train bases (Apache-2.0, at or under 8B).
- Provenance allow-list for JSONL answers is independent and includes `gemma`
  and `muse-glimmer` next to `mistral`; frontier models stay banned.
