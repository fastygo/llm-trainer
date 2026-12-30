package trainer

import (
	"context"
	"encoding/json"
	"fmt"
	"strings"

	"github.com/fastygo/llm-trainer/pkg/judge"
	"github.com/fastygo/server/pkg/domain"
	"github.com/fastygo/server/pkg/ports"
)

// ScoreConfig is the per-suite scoring recipe shown in the UI.
type ScoreConfig struct {
	Axes      []string `json:"axes"`
	Threshold float64  `json:"threshold"`
	Judge     string   `json:"judge"`
}

func defaultScoreConfig() ScoreConfig {
	return ScoreConfig{Axes: judge.AllAxes(), Threshold: DefaultPromoteThreshold, Judge: "human"}
}

func validAxis(axis string) bool {
	for _, a := range judge.AllAxes() {
		if a == axis {
			return true
		}
	}
	return false
}

func (m *Module) handleEvalScoreConfig(ctx context.Context, req ports.ActionRequest) (any, error) {
	var in struct {
		SuiteID string      `json:"suiteId"`
		Config  ScoreConfig `json:"config"`
		Save    bool        `json:"save"`
	}
	if err := json.Unmarshal(req.Input, &in); err != nil || strings.TrimSpace(in.SuiteID) == "" {
		return nil, fmt.Errorf("%w: suiteId is required", domain.ErrValidation)
	}
	suite, err := m.svc.GetRecord(ctx, req.Principal, req.DatasetID, ColEvalSuites, in.SuiteID)
	if err != nil {
		return nil, err
	}
	cfg := defaultScoreConfig()
	if raw, err := json.Marshal(suite.Data["scoreConfig"]); err == nil {
		_ = json.Unmarshal(raw, &cfg)
	}
	if in.Save {
		if len(in.Config.Axes) > 0 {
			cfg.Axes = in.Config.Axes
		}
		if in.Config.Threshold > 0 {
			cfg.Threshold = in.Config.Threshold
		}
		if in.Config.Judge != "" {
			if err := gateJudgeName(in.Config.Judge); err != nil {
				return nil, err
			}
			cfg.Judge = in.Config.Judge
		}
		out, err := m.svc.PatchRecord(ctx, req.Principal, req.DatasetID, ColEvalSuites, suite.ID, map[string]any{
			"scoreConfig": cfg,
		}, suite.Version)
		if err != nil {
			return nil, err
		}
		return map[string]any{"record": out, "config": cfg}, nil
	}
	return map[string]any{"config": cfg, "suiteId": suite.ID}, nil
}

func (m *Module) handleEvalCompare(ctx context.Context, req ports.ActionRequest) (any, error) {
	var in struct {
		LeftID  string `json:"leftId"`
		RightID string `json:"rightId"`
	}
	if err := json.Unmarshal(req.Input, &in); err != nil || in.LeftID == "" || in.RightID == "" {
		return nil, fmt.Errorf("%w: leftId and rightId are required", domain.ErrValidation)
	}
	left, err := m.svc.GetRecord(ctx, req.Principal, req.DatasetID, ColExperiments, in.LeftID)
	if err != nil {
		return nil, err
	}
	right, err := m.svc.GetRecord(ctx, req.Principal, req.DatasetID, ColExperiments, in.RightID)
	if err != nil {
		return nil, err
	}
	ls := summaryFromAny(left.Data["summary"])
	rs := summaryFromAny(right.Data["summary"])
	delta := 0.0
	if ls != nil && rs != nil {
		delta = round2(rs.Mean - ls.Mean)
	}
	return map[string]any{
		"left":           map[string]any{"id": left.ID, "name": left.Data["name"], "summary": ls},
		"right":          map[string]any{"id": right.ID, "name": right.Data["name"], "summary": rs},
		"delta":          delta,
		"candidateBases": candidateBasesPayload(),
	}, nil
}
