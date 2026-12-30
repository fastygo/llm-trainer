package trainer

import (
	"context"
	"encoding/json"
	"fmt"
	"strings"

	"github.com/fastygo/llm-trainer/pkg/record"
	"github.com/fastygo/server/pkg/domain"
	"github.com/fastygo/server/pkg/ports"
)

func (m *Module) handleValidate(_ context.Context, req ports.ActionRequest) (any, error) {
	var in struct {
		JSONL string `json:"jsonl"`
		File  string `json:"file"`
	}
	if err := json.Unmarshal(req.Input, &in); err != nil {
		return nil, fmt.Errorf("%w: invalid validate payload", domain.ErrValidation)
	}
	if strings.TrimSpace(in.JSONL) == "" {
		return nil, fmt.Errorf("%w: jsonl is required", domain.ErrValidation)
	}
	rep := record.ValidateJSONL(strings.NewReader(in.JSONL), in.File)
	return rep, nil
}
