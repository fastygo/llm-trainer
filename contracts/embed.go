// Package contracts embeds the published llm-trainer/v1 JSON Schema files.
package contracts

import "embed"

// FS is the stable contract tree (llm-trainer/v1/*.schema.json and SHA256SUMS).
//
//go:embed llm-trainer/v1
var FS embed.FS

// ContractID is the only accepted training-record contract version.
const ContractID = "llm-trainer/v1"
