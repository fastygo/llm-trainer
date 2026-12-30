package trainer

import (
	"context"
	"encoding/json"
	"fmt"
	"strings"

	"github.com/fastygo/server/pkg/domain"
	"github.com/fastygo/server/pkg/ports"
)

const (
	// DefaultMaxSweepTrials is the default r×LR cartesian cap.
	DefaultMaxSweepTrials = 6
	// HardMaxSweepTrials is the hard cap even when the caller sets maxTrials.
	HardMaxSweepTrials = 8
	// DefaultOverfitRatio flags eval_loss > train_loss * (1 + ratio).
	DefaultOverfitRatio = 0.2
	// DefaultEarlyStoppingPatience is the val-loss patience (steps) for HF early stopping.
	DefaultEarlyStoppingPatience = 2

	SweepStatusPending  = "pending_approval"
	SweepStatusApproved = "approved"
	SweepStatusComplete = "completed"
)

type sweepCell struct {
	R  int
	LR float64
}

func (m *Module) handleSweepsCreate(ctx context.Context, req ports.ActionRequest) (any, error) {
	var in struct {
		Name          string    `json:"name"`
		Type          string    `json:"type"`
		DatasetID     string    `json:"datasetId"`
		EvalSuiteID   string    `json:"evalSuiteId"`
		Recipe        Recipe    `json:"recipe"`
		Ranks         []int     `json:"ranks"`
		LearningRates []float64 `json:"learningRates"`
		MaxTrials     int       `json:"maxTrials"`
	}
	if err := json.Unmarshal(req.Input, &in); err != nil {
		return nil, fmt.Errorf("%w: invalid sweeps.create payload", domain.ErrValidation)
	}
	if strings.TrimSpace(in.DatasetID) == "" {
		return nil, fmt.Errorf("%w: datasetId is required", domain.ErrValidation)
	}
	runType := strings.ToLower(strings.TrimSpace(in.Type))
	if runType == "" {
		runType = RunSFT
	}
	if runType != RunSFT && runType != RunDPO {
		return nil, fmt.Errorf("%w: sweep type must be sft or dpo", domain.ErrValidation)
	}
	maxTrials := in.MaxTrials
	if maxTrials <= 0 {
		maxTrials = DefaultMaxSweepTrials
	}
	if maxTrials > HardMaxSweepTrials {
		return nil, fmt.Errorf("%w: maxTrials cannot exceed %d", domain.ErrValidation, HardMaxSweepTrials)
	}
	base := defaultRecipe(in.Recipe)
	cells := expandSweepGrid(base, in.Ranks, in.LearningRates)
	if len(cells) == 0 {
		return nil, fmt.Errorf("%w: sweep grid is empty", domain.ErrValidation)
	}
	if len(cells) > maxTrials {
		return nil, fmt.Errorf("%w: bounded r×LR sweep allows at most %d trials (got %d); pass fewer ranks or learningRates", domain.ErrValidation, maxTrials, len(cells))
	}

	name := strings.TrimSpace(in.Name)
	if name == "" {
		name = "sweep-" + in.DatasetID
	}
	sweep, err := m.svc.CreateRecord(ctx, req.Principal, req.DatasetID, ColSweeps, "", map[string]any{
		"name":          name,
		"datasetId":     in.DatasetID,
		"type":          runType,
		"status":        SweepStatusPending,
		"recipe":        base,
		"ranks":         uniqueRanks(cells),
		"learningRates": uniqueLRs(cells),
		"runIds":        []string{},
		"maxTrials":     maxTrials,
	})
	if err != nil {
		return nil, err
	}

	runIDs := make([]string, 0, len(cells))
	estimates := make([]Estimate, 0, len(cells))
	var total Estimate
	for _, cell := range cells {
		cellRecipe := base
		cellRecipe.LoRAR = cell.R
		cellRecipe.LearningRate = cell.LR
		if cellRecipe.LoRAAlpha == 0 || in.Recipe.LoRAAlpha == 0 {
			cellRecipe.LoRAAlpha = cell.R * 2
		}
		if cellRecipe.EarlyStoppingPatience == 0 {
			cellRecipe.EarlyStoppingPatience = DefaultEarlyStoppingPatience
		}
		if cellRecipe.OverfitRatio == 0 {
			cellRecipe.OverfitRatio = DefaultOverfitRatio
		}
		cellRecipe.SweepID = sweep.ID
		payload, err := json.Marshal(map[string]any{
			"name":        fmt.Sprintf("%s-r%d-lr%.0e", name, cell.R, cell.LR),
			"type":        runType,
			"datasetId":   in.DatasetID,
			"evalSuiteId": in.EvalSuiteID,
			"recipe":      cellRecipe,
		})
		if err != nil {
			return nil, err
		}
		created, err := m.handleRunCreate(ctx, ports.ActionRequest{
			Principal: req.Principal,
			DatasetID: req.DatasetID,
			Input:     payload,
		})
		if err != nil {
			return nil, err
		}
		wrap := created.(map[string]any)
		rec := wrap["record"].(domain.Record)
		runIDs = append(runIDs, rec.ID)
		if est, ok := wrap["estimate"].(Estimate); ok {
			estimates = append(estimates, est)
			total.CostUSD = round2(total.CostUSD + est.CostUSD)
			total.Seconds += est.Seconds
			if est.RequiresGPU {
				total.RequiresGPU = true
			}
		}
	}
	total.Note = "Planning estimate for the whole sweep, not a quote. Owner must approve before GPU spend."
	patched, err := m.svc.PatchRecord(ctx, req.Principal, req.DatasetID, ColSweeps, sweep.ID, map[string]any{
		"runIds":          runIDs,
		"estimateCostUsd": total.CostUSD,
		"estimateSeconds": total.Seconds,
		"requiresGpu":     total.RequiresGPU,
	}, sweep.Version)
	if err != nil {
		return nil, err
	}
	return map[string]any{
		"record":   patched,
		"runIds":   runIDs,
		"trials":   len(runIDs),
		"estimate": total,
		"message":  "Sweep trials created as pending_approval. Call trainer.sweeps.approve (owner-only) before GPU spend.",
	}, nil
}

func (m *Module) handleSweepsApprove(ctx context.Context, req ports.ActionRequest) (any, error) {
	var in struct {
		SweepID string `json:"sweepId"`
	}
	if err := json.Unmarshal(req.Input, &in); err != nil || strings.TrimSpace(in.SweepID) == "" {
		return nil, fmt.Errorf("%w: sweepId is required", domain.ErrValidation)
	}
	sweep, err := m.svc.GetRecord(ctx, req.Principal, req.DatasetID, ColSweeps, in.SweepID)
	if err != nil {
		return nil, err
	}
	approved := 0
	for _, id := range stringSlice(sweep.Data["runIds"]) {
		payload, _ := json.Marshal(map[string]any{"runId": id})
		if _, err := m.handleRunApprove(ctx, ports.ActionRequest{
			Principal: req.Principal,
			DatasetID: req.DatasetID,
			Input:     payload,
		}); err != nil {
			// Skip children that are no longer pending (already approved/cancelled).
			if !strings.Contains(err.Error(), "not pending_approval") {
				return nil, err
			}
			continue
		}
		approved++
	}
	out, err := m.svc.PatchRecord(ctx, req.Principal, req.DatasetID, ColSweeps, sweep.ID, map[string]any{
		"status": SweepStatusApproved,
	}, sweep.Version)
	if err != nil {
		return nil, err
	}
	return map[string]any{"record": out, "approved": approved}, nil
}

func (m *Module) handleSweepsCompare(ctx context.Context, req ports.ActionRequest) (any, error) {
	var in struct {
		SweepID string `json:"sweepId"`
	}
	if err := json.Unmarshal(req.Input, &in); err != nil || strings.TrimSpace(in.SweepID) == "" {
		return nil, fmt.Errorf("%w: sweepId is required", domain.ErrValidation)
	}
	sweep, err := m.svc.GetRecord(ctx, req.Principal, req.DatasetID, ColSweeps, in.SweepID)
	if err != nil {
		return nil, err
	}
	trials := make([]map[string]any, 0)
	var winner map[string]any
	winnerLoss := 0.0
	haveWinner := false
	allDone := true
	for _, id := range stringSlice(sweep.Data["runIds"]) {
		run, rerr := m.svc.GetRecord(ctx, req.Principal, req.DatasetID, ColRuns, id)
		if rerr != nil {
			return nil, rerr
		}
		recipe := recipeFromAny(run.Data["recipe"])
		metrics, _ := run.Data["metrics"].(map[string]any)
		if metrics == nil {
			metrics = map[string]any{}
		}
		st := asString(run.Data["status"])
		if st != StatusSucceeded && st != StatusFailed && st != StatusCancelled && st != StatusRejected {
			allDone = false
		}
		row := map[string]any{
			"runId":        run.ID,
			"name":         run.Data["name"],
			"status":       st,
			"loraR":        recipe.LoRAR,
			"learningRate": recipe.LearningRate,
			"loss":         asFloat64(metrics["loss"]),
			"evalLoss":     asFloat64(metrics["eval_loss"]),
			"overfit":      asBool(metrics["overfit"]),
			"metrics":      metrics,
		}
		trials = append(trials, row)
		if st != StatusSucceeded || asBool(metrics["overfit"]) {
			continue
		}
		score := asFloat64(metrics["eval_loss"])
		if score <= 0 {
			score = asFloat64(metrics["loss"])
		}
		if !haveWinner || score < winnerLoss {
			winner = row
			winnerLoss = score
			haveWinner = true
		}
	}
	summary := map[string]any{
		"trials":      trials,
		"winnerRunId": "",
		"winner":      winner,
		"note":        "Winner is the lowest val loss among succeeded trials that did not overfit.",
	}
	patch := map[string]any{"summary": summary}
	if haveWinner {
		summary["winnerRunId"] = winner["runId"]
		patch["winnerRunId"] = winner["runId"]
	}
	if allDone {
		patch["status"] = SweepStatusComplete
	}
	if _, err := m.svc.PatchRecord(ctx, req.Principal, req.DatasetID, ColSweeps, sweep.ID, patch, sweep.Version); err != nil {
		return nil, err
	}
	return summary, nil
}

func expandSweepGrid(base Recipe, ranks []int, lrs []float64) []sweepCell {
	if len(ranks) == 0 {
		if base.LoRAR > 0 {
			ranks = []int{base.LoRAR}
		} else if base.Preset == "smoke" || base.Stub || strings.EqualFold(base.Device, "cpu") {
			ranks = []int{4}
		} else {
			ranks = []int{8, 16}
		}
	}
	if len(lrs) == 0 {
		if base.LearningRate > 0 {
			lrs = []float64{base.LearningRate}
		} else if base.Preset == "smoke" || base.Stub || strings.EqualFold(base.Device, "cpu") {
			lrs = []float64{2e-4}
		} else {
			lrs = []float64{1e-4, 2e-4}
		}
	}
	out := make([]sweepCell, 0, len(ranks)*len(lrs))
	seen := map[string]bool{}
	for _, r := range ranks {
		if r < 1 {
			continue
		}
		for _, lr := range lrs {
			if lr <= 0 {
				continue
			}
			key := fmt.Sprintf("%d:%g", r, lr)
			if seen[key] {
				continue
			}
			seen[key] = true
			out = append(out, sweepCell{R: r, LR: lr})
		}
	}
	return out
}

func annotateOverfit(metrics map[string]any, recipe Recipe) {
	if metrics == nil {
		return
	}
	ratio := recipe.OverfitRatio
	if ratio <= 0 {
		ratio = DefaultOverfitRatio
	}
	train := asFloat64(metrics["loss"])
	eval := asFloat64(metrics["eval_loss"])
	overfit := eval > 0 && train > 0 && eval > train*(1+ratio)
	metrics["overfit"] = overfit
	metrics["overfitRatio"] = ratio
}

func uniqueRanks(cells []sweepCell) []int {
	seen := map[int]bool{}
	var out []int
	for _, c := range cells {
		if seen[c.R] {
			continue
		}
		seen[c.R] = true
		out = append(out, c.R)
	}
	return out
}

func uniqueLRs(cells []sweepCell) []float64 {
	seen := map[float64]bool{}
	var out []float64
	for _, c := range cells {
		if seen[c.LR] {
			continue
		}
		seen[c.LR] = true
		out = append(out, c.LR)
	}
	return out
}
