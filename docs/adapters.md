# Adapter-first lifecycle

Generation fine-tunes produce a **versioned LoRA adapter**, not a serving
GGUF. Serving Q8_0 exists only after owner-approved merge.

REST = MCP = CLI = UI (`trainer.adapters.*`). See
[docs/parity-matrix.md](parity-matrix.md) and
[ADR-0012](adr/ADR-0012-adapter-first-lifecycle.md).

## Artifact

`runs.report` on SFT/DPO creates:

- an `adapters` record (`version` 1, or parent version + 1 when
  `recipe.fromAdapterId` is set)
- an unmerged `models` row (`merged=false`, `adapterId` set)

Embedding runs stay merged Q8_0 on report and do not create adapters.

## Eval

`trainer.adapters.eval` scores the adapter as **base Q8_0 GGUF + LoRA**
(`evalMode=base_q8_lora`). It reuses the arena (holdout + unseen). Stub
judge cannot pass; human holdout labels still apply.

## Merge (owner-only)

`trainer.adapters.merge` requires a passing `base_q8_lora` eval. Agents
without the owner token are refused (`CapApprove`).

- Stub recipes merge inline (reuse the stub GGUF marker).
- Real recipes queue a `type=merge` run (already approved). The worker
  `merge_and_unload`s the PEFT adapter and converts with llama.cpp to
  Q8_0. Train time does **not** merge or convert.

`runs.create` rejects `type=merge`; only `adapters.merge` creates those
jobs.

## Continue and compare

`trainer.adapters.continue` creates a **pending_approval** SFT or DPO run
(`recipe.fromAdapterId`). Owner `runs.approve` is still required.

`trainer.adapters.compare` is a Langfuse-style side-by-side of two
adapter eval summaries.

## Promote

Generation `trainer.models.promote` requires `merged=true` and
`quant=gguf_q8_0`, plus a passing eval (same stub-judge / holdout gates
as before). Embeddings are unchanged.

CPU smoke: SFT → adapters.eval → adapters.merge → DPO continue → eval →
merge → promote.
