# Bounded r×LR sweeps

A sweep is a small cartesian grid of LoRA rank (`loraR`) × learning rate.
Trials are ordinary runs: they stay `pending_approval` until the **owner**
approves. That is the GPU spend gate (`trainer.gpu.start` already refuses
unapproved runs).

REST = MCP = CLI = UI. See [docs/parity-matrix.md](parity-matrix.md) and
[ADR-0013](adr/ADR-0013-bounded-rx-lr-sweeps.md).

## Bounds

Default cap is **6** trials; hard cap is **8**. A 4×4 grid is refused.
Smoke/CPU/stub defaults to a **single** cell from the recipe.

Typical GPU grid: `ranks=[8,16]`, `learningRates=[1e-4, 2e-4]` (4 trials).
`loraAlpha` defaults to `2 * loraR` per cell.

## Actions

- `trainer.sweeps.create` — expand the grid, create pending child runs.
- `trainer.sweeps.approve` — owner-only; queues every pending child.
- `trainer.sweeps.compare` — Langfuse-style table: rank, LR, train loss,
  val loss, overfit. Winner is the lowest val loss among succeeded
  trials that did **not** overfit.

## Early stopping and overfit

Each trial recipe carries `earlyStoppingPatience` (default 2) and
`overfitRatio` (default 0.2). The worker loads the best checkpoint by
`eval_loss` and stops when val loss does not improve for `patience`
eval steps. A trial is `overfit` when
`eval_loss > train_loss * (1 + overfitRatio)`.
