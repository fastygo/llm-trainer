# Action parity matrix

Generated from `trainer.ActionCatalog()`. REST, MCP, and CLI always match.
UI is the operator console and panel. Worker-only actions are CLI/REST/MCP only.

| Action | REST | MCP | CLI | UI | Owner-only | Worker-only |
| --- | --- | --- | --- | --- | --- | --- |
| `trainer.validate` | yes | yes | yes | yes | no | no |
| `trainer.import_jsonl` | yes | yes | yes | yes | no | no |
| `trainer.datasets.publish` | yes | yes | yes | yes | no | no |
| `trainer.batches.create` | yes | yes | yes | yes | no | no |
| `trainer.batches.queue` | yes | yes | yes | yes | no | no |
| `trainer.batches.review` | yes | yes | yes | yes | no | no |
| `trainer.batches.accept` | yes | yes | yes | yes | yes | no |
| `trainer.batches.return` | yes | yes | yes | yes | yes | no |
| `trainer.batches.calibration` | yes | yes | yes | yes | no | no |
| `trainer.datasets.mine_hard_negatives` | yes | yes | yes | yes | no | no |
| `trainer.runs.create` | yes | yes | yes | yes | no | no |
| `trainer.runs.approve` | yes | yes | yes | yes | yes | no |
| `trainer.runs.reject` | yes | yes | yes | yes | yes | no |
| `trainer.runs.cancel` | yes | yes | yes | yes | no | no |
| `trainer.runs.claim` | yes | yes | yes | no | no | yes |
| `trainer.runs.report` | yes | yes | yes | no | no | yes |
| `trainer.runs.next_queued` | yes | yes | yes | no | no | yes |
| `trainer.models.bases` | yes | yes | yes | yes | no | no |
| `trainer.recipes.validate` | yes | yes | yes | yes | no | no |
| `trainer.recipes.presets` | yes | yes | yes | yes | no | no |
| `trainer.models.promote` | yes | yes | yes | yes | yes | no |
| `trainer.adapters.eval` | yes | yes | yes | yes | no | no |
| `trainer.adapters.compare` | yes | yes | yes | yes | no | no |
| `trainer.adapters.merge` | yes | yes | yes | yes | yes | no |
| `trainer.adapters.continue` | yes | yes | yes | yes | no | no |
| `trainer.sweeps.create` | yes | yes | yes | yes | no | no |
| `trainer.sweeps.approve` | yes | yes | yes | yes | yes | no |
| `trainer.sweeps.compare` | yes | yes | yes | yes | no | no |
| `trainer.models.reindex` | yes | yes | yes | yes | yes | no |
| `trainer.exports.create` | yes | yes | yes | yes | no | no |
| `trainer.bundles.create` | yes | yes | yes | yes | no | no |
| `trainer.eval.score` | yes | yes | yes | yes | no | no |
| `trainer.eval.human_score` | yes | yes | yes | yes | yes | no |
| `trainer.eval.arena` | yes | yes | yes | yes | no | no |
| `trainer.eval.retrieval` | yes | yes | yes | yes | no | no |
| `trainer.eval.reviewer_queue` | yes | yes | yes | yes | no | no |
| `trainer.eval.pairwise` | yes | yes | yes | yes | yes | no |
| `trainer.eval.rag_compare` | yes | yes | yes | yes | no | no |
| `trainer.models.rollback` | yes | yes | yes | yes | yes | no |
| `trainer.eval.score_config` | yes | yes | yes | yes | yes | no |
| `trainer.eval.compare` | yes | yes | yes | yes | no | no |
| `trainer.langfuse.import` | yes | yes | yes | yes | no | no |
| `trainer.gpu.quote` | yes | yes | yes | yes | no | no |
| `trainer.gpu.start` | yes | yes | yes | yes | yes | no |
| `trainer.gpu.stop` | yes | yes | yes | yes | yes | no |
| `trainer.preview` | yes | yes | yes | yes | no | no |
