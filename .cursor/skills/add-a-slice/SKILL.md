# Add a vertical slice

Use this skill when adding a feature to LLM Trainer.

## Shape

One slice = handler + schema + tests + UI screen. API and MCP land before UI.

1. Write the failing tests in `pkg/trainer/<slice>_test.go` (TDD).
2. Add or extend Entity v3 fields in `pkg/schema/schema.go` and the mirror
   `design/modules/trainer/entity.json`.
3. Implement `handleX` on `pkg/trainer.Module`. Register it in `Actions`,
   `ActionCapabilities`, and `MCPTools` (`pkg/trainer/module.go`).
4. If the write path is privileged, keep the collection `Managed: true` in `bind.go`
   and do not allow generic CRUD to skip the action.
5. Add a panel HandleAPI alias in `internal/app/panel.go` only after the REST action works.
6. Add a console view and/or rely on the schema-driven `/admin` list+detail.
7. Document the action in README and, if it is a new screen, in `design/modules/trainer/i18n/en.json`.

## Do not

- Fork `@fastygo/core-tokens` or copy skin CSS into a parallel design system.
- Auto-queue a run from create/import.
- Let frontier provenance into `dataset_items`.
- Add a UI-only code path that does not exist as REST + MCP.

## Check

```sh
go test ./pkg/trainer -count=1 -run <Name>
go vet ./...
```
