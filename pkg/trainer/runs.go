package trainer

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"strings"
	"time"

	"github.com/fastygo/server/pkg/domain"
	"github.com/fastygo/server/pkg/ports"
)

func (m *Module) handleRunCreate(ctx context.Context, req ports.ActionRequest) (any, error) {
	var in struct {
		Name             string `json:"name"`
		Type             string `json:"type"`
		DatasetID        string `json:"datasetId"`
		DatasetVersionID string `json:"datasetVersionId"`
		EvalSuiteID      string `json:"evalSuiteId"`
		Recipe           Recipe `json:"recipe"`
	}
	if err := json.Unmarshal(req.Input, &in); err != nil {
		return nil, fmt.Errorf("%w: invalid runs.create payload", domain.ErrValidation)
	}
	if in.Type == RunMerge {
		return nil, fmt.Errorf("%w: type merge is created by trainer.adapters.merge", domain.ErrValidation)
	}
	if in.Type != RunSFT && in.Type != RunDPO && in.Type != RunEmbedding {
		return nil, fmt.Errorf("%w: type must be sft, dpo or embedding", domain.ErrValidation)
	}
	if in.Type == RunEmbedding && strings.TrimSpace(in.Recipe.Method) == "" {
		in.Recipe.Method = "mnrl"
	}
	if strings.TrimSpace(in.DatasetID) == "" {
		return nil, fmt.Errorf("%w: datasetId is required", domain.ErrValidation)
	}
	if _, err := m.svc.GetRecord(ctx, req.Principal, req.DatasetID, ColDatasets, in.DatasetID); err != nil {
		return nil, fmt.Errorf("%w: unknown training dataset %q", domain.ErrNotFound, in.DatasetID)
	}
	var ver domain.Record
	var err error
	if strings.TrimSpace(in.DatasetVersionID) != "" {
		ver, err = m.svc.GetRecord(ctx, req.Principal, req.DatasetID, ColDatasetVersions, in.DatasetVersionID)
		if err != nil {
			return nil, fmt.Errorf("%w: unknown dataset version %q", domain.ErrNotFound, in.DatasetVersionID)
		}
		if asString(ver.Data["datasetId"]) != in.DatasetID {
			return nil, fmt.Errorf("%w: dataset version %s does not belong to dataset %s", domain.ErrValidation, in.DatasetVersionID, in.DatasetID)
		}
	} else {
		ver, err = m.latestDatasetVersion(ctx, req.Principal, req.DatasetID, in.DatasetID)
		if err != nil {
			return nil, err
		}
	}
	trainCount := int(asInt64(ver.Data["trainCount"]))
	if trainCount <= 0 {
		return nil, fmt.Errorf("%w: no train-split records; refusing to create a run on an empty train set", domain.ErrValidation)
	}
	recipe := defaultRecipe(in.Recipe)
	base := recipe.BaseModel
	if strings.TrimSpace(base) == "" {
		return nil, fmt.Errorf("%w: recipe.baseModel is required", domain.ErrValidation)
	}
	if err := gateBaseModel(recipe); err != nil {
		return nil, err
	}
	if err := gateRecipeRoles(recipe); err != nil {
		return nil, err
	}
	if recipe.ExportQuant == "" {
		recipe.ExportQuant = "gguf_q8_0"
	}
	if err := gateRecipeDocument(recipe); err != nil {
		return nil, err
	}
	suiteID := strings.TrimSpace(in.EvalSuiteID)
	if suiteID == "" {
		suites, err := m.svc.QueryRecords(ctx, req.Principal, req.DatasetID, ColEvalSuites, domain.Query{
			Filter: map[string]string{"status": "active"},
			Limit:  1,
		})
		if err != nil {
			return nil, err
		}
		if len(suites.Records) == 0 {
			return nil, fmt.Errorf("%w: an active eval suite is required before creating a run", domain.ErrValidation)
		}
		suiteID = suites.Records[0].ID
	} else if _, err := m.svc.GetRecord(ctx, req.Principal, req.DatasetID, ColEvalSuites, suiteID); err != nil {
		return nil, fmt.Errorf("%w: unknown eval suite %q", domain.ErrNotFound, suiteID)
	}
	if strings.TrimSpace(recipe.FromAdapterID) != "" {
		ad, aerr := m.svc.GetRecord(ctx, req.Principal, req.DatasetID, ColAdapters, recipe.FromAdapterID)
		if aerr != nil {
			return nil, fmt.Errorf("%w: unknown fromAdapterId %s", domain.ErrNotFound, recipe.FromAdapterID)
		}
		if strings.TrimSpace(recipe.FromRunID) == "" {
			recipe.FromRunID = asString(ad.Data["fromRunId"])
		}
	}
	if in.Type == RunDPO && !recipe.Stub && strings.TrimSpace(recipe.FromRunID) == "" && strings.TrimSpace(recipe.FromAdapterID) == "" {
		return nil, fmt.Errorf("%w: dpo runs require recipe.fromRunId or recipe.fromAdapterId (SFT adapter) unless stub is true", domain.ErrValidation)
	}
	est := EstimateRecipe(recipe, trainCount)
	name := in.Name
	if name == "" {
		name = in.Type + "-" + in.DatasetID
	}
	runData := map[string]any{
		"name":               name,
		"type":               in.Type,
		"baseModel":          base,
		"datasetId":          in.DatasetID,
		"datasetVersionId":   ver.ID,
		"datasetVersionHash": asString(ver.Data["hash"]),
		"trainRecordIds":     trainIDsFromVersion(ver),
		"evalSuiteId":        suiteID,
		"recipe":             recipe,
		"status":             StatusPendingApproval,
		"approvalState":      ApprovalPending,
		"estimateCostUsd":    est.CostUSD,
		"estimateSeconds":    est.Seconds,
	}
	if strings.TrimSpace(recipe.FromAdapterID) != "" {
		runData["fromAdapterId"] = recipe.FromAdapterID
	}
	if strings.TrimSpace(recipe.SweepID) != "" {
		runData["sweepId"] = recipe.SweepID
	}
	rec, err := m.svc.CreateRecord(ctx, req.Principal, req.DatasetID, ColRuns, "", runData)
	if err != nil {
		return nil, err
	}
	return map[string]any{
		"record":   rec,
		"estimate": est,
		"message":  "Run created as pending_approval. Call trainer.runs.approve to queue it. This is a planning estimate, not a quote.",
	}, nil
}

func (m *Module) handleRunApprove(ctx context.Context, req ports.ActionRequest) (any, error) {
	id, err := recordID(req.Input)
	if err != nil {
		return nil, err
	}
	rec, err := m.svc.GetRecord(ctx, req.Principal, req.DatasetID, ColRuns, id)
	if err != nil {
		return nil, err
	}
	if asString(rec.Data["status"]) != StatusPendingApproval {
		return nil, fmt.Errorf("%w: run %s is %s, not pending_approval", domain.ErrValidation, id, rec.Data["status"])
	}
	now := time.Now().UTC().Format(time.RFC3339)
	out, err := m.svc.PatchRecord(ctx, req.Principal, req.DatasetID, ColRuns, id, map[string]any{
		"status":        StatusQueued,
		"approvalState": ApprovalApproved,
		"approvedBy":    req.Principal.ID(),
		"approvedAt":    now,
	}, rec.Version)
	if err != nil {
		return nil, err
	}
	return map[string]any{"record": out}, nil
}

func (m *Module) handleRunReject(ctx context.Context, req ports.ActionRequest) (any, error) {
	id, err := recordID(req.Input)
	if err != nil {
		return nil, err
	}
	rec, err := m.svc.GetRecord(ctx, req.Principal, req.DatasetID, ColRuns, id)
	if err != nil {
		return nil, err
	}
	if asString(rec.Data["status"]) != StatusPendingApproval {
		return nil, fmt.Errorf("%w: run %s is %s, not pending_approval", domain.ErrValidation, id, rec.Data["status"])
	}
	out, err := m.svc.PatchRecord(ctx, req.Principal, req.DatasetID, ColRuns, id, map[string]any{
		"status":        StatusRejected,
		"approvalState": ApprovalRejected,
		"approvedBy":    req.Principal.ID(),
		"approvedAt":    time.Now().UTC().Format(time.RFC3339),
	}, rec.Version)
	if err != nil {
		return nil, err
	}
	return map[string]any{"record": out}, nil
}

func (m *Module) handleRunCancel(ctx context.Context, req ports.ActionRequest) (any, error) {
	id, err := recordID(req.Input)
	if err != nil {
		return nil, err
	}
	rec, err := m.svc.GetRecord(ctx, req.Principal, req.DatasetID, ColRuns, id)
	if err != nil {
		return nil, err
	}
	st := asString(rec.Data["status"])
	if st != StatusPendingApproval && st != StatusQueued && st != StatusRunning {
		return nil, fmt.Errorf("%w: cannot cancel a run in status %s", domain.ErrValidation, st)
	}
	out, err := m.svc.PatchRecord(ctx, req.Principal, req.DatasetID, ColRuns, id, map[string]any{
		"status": StatusCancelled,
	}, rec.Version)
	if err != nil {
		return nil, err
	}
	return map[string]any{"record": out}, nil
}

func (m *Module) handleNextQueued(ctx context.Context, req ports.ActionRequest) (any, error) {
	page, err := m.svc.QueryRecords(ctx, req.Principal, req.DatasetID, ColRuns, domain.Query{
		Filter: map[string]string{"status": StatusQueued},
		Limit:  1,
	})
	if err != nil {
		return nil, err
	}
	if len(page.Records) == 0 {
		return map[string]any{"record": nil}, nil
	}
	return map[string]any{"record": page.Records[0]}, nil
}

func (m *Module) handleRunClaim(ctx context.Context, req ports.ActionRequest) (any, error) {
	var in struct {
		RunID    string `json:"runId"`
		WorkerID string `json:"workerId"`
	}
	_ = json.Unmarshal(req.Input, &in)
	worker := in.WorkerID
	if worker == "" {
		worker = req.Principal.ID()
	}
	explicit := strings.TrimSpace(in.RunID) != ""
	for attempt := 0; attempt < 8; attempt++ {
		rec, ok, err := m.findClaimable(ctx, req, in.RunID)
		if err != nil {
			return nil, err
		}
		if !ok {
			if explicit && rec.ID != "" {
				return nil, fmt.Errorf("%w: run %s is %s, not claimable (approve first or wait for lease expiry)", domain.ErrValidation, rec.ID, rec.Data["status"])
			}
			return map[string]any{"record": nil, "claimed": false}, nil
		}
		out, err := m.holdLease(ctx, req, rec, worker)
		if err != nil {
			if errors.Is(err, domain.ErrVersionConflict) {
				if explicit {
					return nil, fmt.Errorf("%w: run %s was claimed by another worker", domain.ErrVersionConflict, rec.ID)
				}
				continue
			}
			return nil, err
		}
		return map[string]any{"record": out, "claimed": true, "leaseToken": out.Data["leaseToken"], "leaseUntil": out.Data["leaseUntil"]}, nil
	}
	return map[string]any{"record": nil, "claimed": false}, nil
}

type runReportInput struct {
	RunID          string         `json:"runId"`
	Status         string         `json:"status"`
	Metrics        map[string]any `json:"metrics"`
	Error          string         `json:"error"`
	OutputModelID  string         `json:"outputModelId"`
	ActualSeconds  int            `json:"actualSeconds"`
	ArtifactPath   string         `json:"artifactPath"`
	AdapterPath    string         `json:"adapterPath"`
	Quant          string         `json:"quant"`
	ArtifactSHA256 string         `json:"artifactSha256"`
	WorkerID       string         `json:"workerId"`
	LeaseToken     string         `json:"leaseToken"`
}

func (m *Module) handleRunReport(ctx context.Context, req ports.ActionRequest) (any, error) {
	var in runReportInput
	if err := json.Unmarshal(req.Input, &in); err != nil || strings.TrimSpace(in.RunID) == "" {
		return nil, fmt.Errorf("%w: runId is required", domain.ErrValidation)
	}
	rec, err := m.svc.GetRecord(ctx, req.Principal, req.DatasetID, ColRuns, in.RunID)
	if err != nil {
		return nil, err
	}
	st := asString(rec.Data["status"])
	if st != StatusRunning && st != StatusQueued {
		return nil, fmt.Errorf("%w: cannot report on run in status %s", domain.ErrValidation, st)
	}
	if !leaseHolds(rec, in.WorkerID, in.LeaseToken) {
		return nil, fmt.Errorf("%w: lease mismatch; this worker does not hold run %s", domain.ErrForbidden, in.RunID)
	}
	next := in.Status
	if next == "" {
		next = StatusSucceeded
	}
	if next != StatusSucceeded && next != StatusFailed && next != StatusRunning {
		return nil, fmt.Errorf("%w: status must be running, succeeded or failed", domain.ErrValidation)
	}
	patch := map[string]any{"status": next}
	if next == StatusRunning {
		patch["leaseUntil"] = m.clock().Add(m.ttl()).Format(time.RFC3339)
	}
	if in.Metrics != nil {
		annotateOverfit(in.Metrics, recipeFromAny(rec.Data["recipe"]))
		patch["metrics"] = in.Metrics
	}
	if in.Error != "" {
		patch["error"] = in.Error
	}
	if in.ActualSeconds > 0 {
		patch["actualSeconds"] = in.ActualSeconds
	}
	if in.OutputModelID != "" {
		patch["outputModelId"] = in.OutputModelID
	}
	if in.AdapterPath != "" {
		patch["adapterPath"] = in.AdapterPath
	}
	if next == StatusSucceeded && in.OutputModelID == "" {
		if err := m.registerTrainOutput(ctx, req, rec, in, patch); err != nil {
			return nil, err
		}
	}
	out, err := m.svc.PatchRecord(ctx, req.Principal, req.DatasetID, ColRuns, rec.ID, patch, rec.Version)
	if err != nil {
		return nil, err
	}
	return map[string]any{"record": out}, nil
}

func recordID(input json.RawMessage) (string, error) {
	var in struct {
		RunID    string `json:"runId"`
		RecordID string `json:"recordId"`
		ID       string `json:"id"`
	}
	if err := json.Unmarshal(input, &in); err != nil {
		return "", fmt.Errorf("%w: invalid payload", domain.ErrValidation)
	}
	id := strings.TrimSpace(in.RunID)
	if id == "" {
		id = strings.TrimSpace(in.RecordID)
	}
	if id == "" {
		id = strings.TrimSpace(in.ID)
	}
	if id == "" {
		return "", fmt.Errorf("%w: runId is required", domain.ErrValidation)
	}
	return id, nil
}

func defaultQuant(q string) string {
	if q == "" {
		return "gguf_q8_0"
	}
	return q
}
