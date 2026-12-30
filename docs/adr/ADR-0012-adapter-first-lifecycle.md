# ADR-0012: Adapter-first lifecycle (eval, then merge Q8_0)

Status: accepted
Date: 2026-12-30

## Context

SFT/DPO previously merged LoRA and converted to GGUF Q8_0 at train
time. That made the adapter a disposable side file and mixed training
with an irreversible serving export. The owner wants the adapter as the
versioned artifact: eval as base Q8_0 + GGUF LoRA, continue-from-adapter
with version comparison, and merge only after owner approval gated on
that eval.

## Decision

1. `adapters` is a managed collection. SFT/DPO `runs.report` creates an
   adapter and an **unmerged** model. Embeddings stay merged on report.
2. `trainer.adapters.eval` runs the arena with `evalMode=base_q8_lora`.
3. `trainer.adapters.merge` is owner-only (`CapApprove`). It refuses a
   failed eval. Stub merges inline; real work queues `type=merge` so
   Q8_0 convert still happens after the gate. `runs.create` cannot
   create merge runs.
4. `trainer.adapters.continue` creates a pending SFT/DPO run with
   `fromAdapterId` (version N+1 on the next report).
5. `trainer.adapters.compare` compares two adapter eval summaries.
6. Generation promote and GGUF export require `merged` + `gguf_q8_0`.
7. The worker skips `merge_and_unload` and llama.cpp convert during
   generation train.

## Consequences

- CPU smoke is longer (train and convert are separate worker claims).
- Agents can eval and continue; they cannot merge or promote.
- Existing promote tests for generation models must eval+merge first.
