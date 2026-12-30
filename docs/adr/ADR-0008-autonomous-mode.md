# ADR-0008: Autonomous mode (generator and judge)

Status: accepted
Date: 2026-12-30

## Context

The product must work without Langfuse Cloud, without GigaChat keys, and
without YSelfMade. A human reviewer can supply both answers and labels.
When GigaChat is configured it is an optional generator and/or judge.
Frontier APIs are never generators for training data.

Promote must not depend on a stub judge (`ADR-0006`). Human labels on
holdout are enough to close the loop.

## Decision

Two independent knobs:

| Knob | Values | Default |
| --- | --- | --- |
| generator | `self` \| `human` \| `gigachat` | `self` |
| judge | `human` \| `local` \| `gigachat` | `human` |

- **generator=self**: the model under train / local allow-listed weights
  (Qwen, gpt-oss, GoDudY, …) produce answers. Provenance records that
  model id.
- **generator=human**: a person writes or edits the assistant turn
  (`human` / `human_edit`).
- **generator=gigachat**: GigaChat-4-708B only, when the owner configured
  it. Freemium / 37B lines stay forbidden.

- **judge=human**: holdout (and promote) wait for `trainer.eval.human_score`.
- **judge=local**: a local non-stub scorer when one is wired; until then
  this value is rejected at run create.
- **judge=gigachat**: optional remote judge when keys exist.

**Human-only holdout gates promote.** Even if generator or judge is
`gigachat` or `self`/`local`, unlabelled holdout rows do not count, and
promote stays fail-closed without human holdout labels
(`ADR-0006`). A fully autonomous day-to-day loop (self + local/gigachat)
can train and score unseen; it cannot promote until a human has labelled
holdout.

Langfuse is not a generator or a judge. It is an optional trace/dataset
adapter that emits `llm-trainer/v1` JSONL.

## Consequences

- Defaults `self` + `human` match CPU smoke: local tiny model, owner
  labels holdout, then promote.
- MCP agents may create runs and import JSONL; they cannot approve spend
  or skip holdout labels.
- Config belongs on the run recipe (`generator`, `judge`), not in
  adapters. When the value is a model id (not `self` / `human` /
  `gigachat` / `stub`), it must be a `pkg/basemodel` catalog entry with
  the matching role (`generator` or `judge`). See ADR-0010.
