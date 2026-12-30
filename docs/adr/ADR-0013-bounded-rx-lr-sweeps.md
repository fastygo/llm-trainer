# ADR-0013: Bounded r×LR sweeps with owner GPU gate

Status: accepted
Date: 2026-12-30

## Context

LoRA rank and learning rate interact. A full grid search on GPU is easy
to accidentally queue. The owner wants a **bounded** r×LR sweep, owner
approval before GPU, Langfuse-style comparison, early stopping on val
loss, and a train/val overfit check.

## Decision

1. `sweeps` is a managed collection. `trainer.sweeps.create` expands a
   cartesian grid into child runs that stay `pending_approval`.
2. Default max 6 trials, hard max 8. Larger grids are refused.
3. `trainer.sweeps.approve` is owner-only (`CapApprove`) and queues the
   children. Agents cannot start GPU spend this way.
4. `trainer.sweeps.compare` ranks succeeded non-overfit trials by val
   loss (Langfuse-style experiment comparison).
5. Worker early-stops on `eval_loss` (`EarlyStoppingCallback`) and flags
   overfit when val loss exceeds train loss by `overfitRatio`.

## Consequences

- CPU smoke is unchanged (no extra worker claims).
- Sweep children are normal adapter-first runs (unmerged until merge).
