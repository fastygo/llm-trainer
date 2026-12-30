# Contract versioning

## Current

`llm-trainer/v1` is the only accepted value of `record.contract`. The
published schema lives at `contracts/llm-trainer/v1/` and is pinned by
`SHA256SUMS`.

## Compatibility rules

- **Patch** (same `v1`): additive optional fields **or a new `oneOf` record
  type** (for example `retrieval`). Existing types stay closed
  (`additionalProperties: false`). Add the field or type to the schema,
  refresh `SHA256SUMS`, keep old golden files valid. Do not mint
  `llm-trainer/v1.1`; see `docs/adr/ADR-0009-retrieval-record-and-embedding.md`.
- **Breaking**: new required field, removed field, changed enum, or a
  different meaning for an existing name → **v2**.

## How v2 would be introduced

1. Add `contracts/llm-trainer/v2/` with its own schema and `SHA256SUMS`.
   Do not edit v1 in place.
2. Set `contracts.ContractID` only after a flag/date. During the overlap,
   Go accepts `llm-trainer/v1` and `llm-trainer/v2` and dispatches to the
   matching schema.
3. Producers keep writing v1 until they opt in. Importers reject unknown
   contract strings the same way they do today.
4. Testdata: `testdata/conformance/v2/` next to `v1/`. Do not rewrite v1
   goldens to v2 in the same change as the schema.
5. Remove v1 only in a later major product version, with a documented
   conversion (`llm-trainer migrate --from v1 --to v2` would live beside
   `validate`).

Unknown `contract` values (`"1.0"`, `"llm-trainer/v0"`, missing key) stay
rejected. There is no silent default.
