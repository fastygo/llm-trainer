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
	// EvalModeBaseQ8LoRA is the adapter eval: base Q8_0 GGUF plus the LoRA adapter.
	EvalModeBaseQ8LoRA = "base_q8_lora"

	AdapterStatusReady      = "ready"
	AdapterStatusEvalPassed = "eval_passed"
	AdapterStatusEvalFailed = "eval_failed"
	AdapterStatusMerged     = "merged"
)

func (m *Module) handleAdaptersEval(ctx context.Context, req ports.ActionRequest) (any, error) {
	var in struct {
		AdapterID string `json:"adapterId"`
		SuiteID   string `json:"suiteId"`
	}
	if err := json.Unmarshal(req.Input, &in); err != nil || strings.TrimSpace(in.AdapterID) == "" {
		return nil, fmt.Errorf("%w: adapterId is required", domain.ErrValidation)
	}
	adapter, err := m.svc.GetRecord(ctx, req.Principal, req.DatasetID, ColAdapters, in.AdapterID)
	if err != nil {
		return nil, err
	}
	suiteID := strings.TrimSpace(in.SuiteID)
	if suiteID == "" {
		suiteID = asString(adapter.Data["evalSuiteId"])
	}
	if suiteID == "" {
		suites, qerr := m.svc.QueryRecords(ctx, req.Principal, req.DatasetID, ColEvalSuites, domain.Query{
			Filter: map[string]string{"status": "active"},
			Limit:  1,
		})
		if qerr != nil {
			return nil, qerr
		}
		if len(suites.Records) == 0 {
			return nil, fmt.Errorf("%w: suiteId is required", domain.ErrValidation)
		}
		suiteID = suites.Records[0].ID
	}
	modelID := asString(adapter.Data["modelId"])
	payload, err := json.Marshal(map[string]any{
		"suiteId":  suiteID,
		"modelId":  modelID,
		"evalMode": EvalModeBaseQ8LoRA,
		"name":     "adapter-eval-" + adapter.ID,
	})
	if err != nil {
		return nil, err
	}
	raw, err := m.handleEvalArena(ctx, ports.ActionRequest{
		Principal: req.Principal,
		DatasetID: req.DatasetID,
		Input:     payload,
	})
	if err != nil {
		return nil, err
	}
	wrap, _ := raw.(map[string]any)
	passed := wrap["passed"] == true
	status := AdapterStatusEvalFailed
	if passed {
		status = AdapterStatusEvalPassed
	}
	adapter, err = m.svc.GetRecord(ctx, req.Principal, req.DatasetID, ColAdapters, adapter.ID)
	if err != nil {
		return nil, err
	}
	if _, err := m.svc.PatchRecord(ctx, req.Principal, req.DatasetID, ColAdapters, adapter.ID, map[string]any{
		"status":      status,
		"evalMode":    EvalModeBaseQ8LoRA,
		"evalSummary": wrap["summary"],
		"evalSuiteId": suiteID,
	}, adapter.Version); err != nil {
		return nil, err
	}
	return map[string]any{
		"adapterId":    adapter.ID,
		"modelId":      modelID,
		"passed":       passed,
		"evalMode":     EvalModeBaseQ8LoRA,
		"experimentId": wrap["experimentId"],
		"summary":      wrap["summary"],
	}, nil
}

func (m *Module) handleAdaptersCompare(ctx context.Context, req ports.ActionRequest) (any, error) {
	var in struct {
		LeftAdapterID  string `json:"leftAdapterId"`
		RightAdapterID string `json:"rightAdapterId"`
	}
	if err := json.Unmarshal(req.Input, &in); err != nil || strings.TrimSpace(in.LeftAdapterID) == "" || strings.TrimSpace(in.RightAdapterID) == "" {
		return nil, fmt.Errorf("%w: leftAdapterId and rightAdapterId are required", domain.ErrValidation)
	}
	left, err := m.svc.GetRecord(ctx, req.Principal, req.DatasetID, ColAdapters, in.LeftAdapterID)
	if err != nil {
		return nil, err
	}
	right, err := m.svc.GetRecord(ctx, req.Principal, req.DatasetID, ColAdapters, in.RightAdapterID)
	if err != nil {
		return nil, err
	}
	ls := summaryFromAny(left.Data["evalSummary"])
	rs := summaryFromAny(right.Data["evalSummary"])
	delta := 0.0
	if ls != nil && rs != nil {
		delta = round2(rs.Mean - ls.Mean)
	}
	return map[string]any{
		"left": map[string]any{
			"id": left.ID, "name": left.Data["name"], "version": left.Data["version"],
			"status": left.Data["status"], "summary": ls,
		},
		"right": map[string]any{
			"id": right.ID, "name": right.Data["name"], "version": right.Data["version"],
			"status": right.Data["status"], "summary": rs,
		},
		"delta":          delta,
		"candidateBases": candidateBasesPayload(),
	}, nil
}

func (m *Module) handleAdaptersMerge(ctx context.Context, req ports.ActionRequest) (any, error) {
	var in struct {
		AdapterID string `json:"adapterId"`
	}
	if err := json.Unmarshal(req.Input, &in); err != nil || strings.TrimSpace(in.AdapterID) == "" {
		return nil, fmt.Errorf("%w: adapterId is required", domain.ErrValidation)
	}
	adapter, err := m.svc.GetRecord(ctx, req.Principal, req.DatasetID, ColAdapters, in.AdapterID)
	if err != nil {
		return nil, err
	}
	if asString(adapter.Data["status"]) == AdapterStatusMerged || asBool(adapter.Data["merged"]) {
		return map[string]any{"adapterId": adapter.ID, "merged": true, "record": adapter}, nil
	}
	if asString(adapter.Data["status"]) != AdapterStatusEvalPassed {
		return nil, fmt.Errorf("%w: trainer.adapters.eval (evalMode=%s) must pass before merge", domain.ErrValidation, EvalModeBaseQ8LoRA)
	}
	sum := summaryFromAny(adapter.Data["evalSummary"])
	if sum == nil || !sum.Passed || sum.EvalMode != EvalModeBaseQ8LoRA {
		return nil, fmt.Errorf("%w: adapter eval must pass in %s mode before merge", domain.ErrValidation, EvalModeBaseQ8LoRA)
	}
	modelID := asString(adapter.Data["modelId"])
	model, err := m.svc.GetRecord(ctx, req.Principal, req.DatasetID, ColModels, modelID)
	if err != nil {
		return nil, err
	}
	recipe := recipeFromAny(adapter.Data["recipe"])
	if recipe.Stub || stubRun(ctx, m, req.Principal, req.DatasetID, asString(adapter.Data["fromRunId"])) {
		return m.mergeAdapterInline(ctx, req, adapter, model)
	}
	est := EstimateRecipe(recipe, 1)
	mergeRun, err := m.svc.CreateRecord(ctx, req.Principal, req.DatasetID, ColRuns, "", map[string]any{
		"name":            "merge-" + adapter.ID,
		"type":            RunMerge,
		"baseModel":       asString(adapter.Data["baseModel"]),
		"datasetId":       asString(adapter.Data["datasetId"]),
		"evalSuiteId":     asString(adapter.Data["evalSuiteId"]),
		"fromAdapterId":   adapter.ID,
		"outputAdapterId": adapter.ID,
		"outputModelId":   model.ID,
		"recipe":          recipeWithFromAdapter(recipe, adapter.ID),
		"status":          StatusQueued,
		"approvalState":   ApprovalApproved,
		"approvedBy":      req.Principal.ID(),
		"approvedAt":      m.clock().Format("2006-01-02T15:04:05Z"),
		"estimateCostUsd": est.CostUSD,
		"estimateSeconds": est.Seconds,
		"trainRecordIds":  []string{},
	})
	if err != nil {
		return nil, err
	}
	return map[string]any{
		"adapterId":  adapter.ID,
		"modelId":    model.ID,
		"merged":     false,
		"queued":     true,
		"mergeRunId": mergeRun.ID,
		"record":     adapter,
	}, nil
}

func (m *Module) mergeAdapterInline(ctx context.Context, req ports.ActionRequest, adapter, model domain.Record) (any, error) {
	artifact := asString(model.Data["artifactPath"])
	if artifact == "" {
		artifact = asString(adapter.Data["adapterPath"])
	}
	if artifact == "" {
		return nil, fmt.Errorf("%w: stub merge needs artifactPath on the unmerged model", domain.ErrValidation)
	}
	sum := strings.TrimSpace(asString(model.Data["artifactSha256"]))
	if sum == "" {
		sum = hashArtifactFile(artifact)
	}
	patchedModel, err := m.svc.PatchRecord(ctx, req.Principal, req.DatasetID, ColModels, model.ID, map[string]any{
		"merged":         true,
		"artifactPath":   artifact,
		"quant":          "gguf_q8_0",
		"artifactSha256": sum,
	}, model.Version)
	if err != nil {
		return nil, err
	}
	patchedAdapter, err := m.svc.PatchRecord(ctx, req.Principal, req.DatasetID, ColAdapters, adapter.ID, map[string]any{
		"status": AdapterStatusMerged,
		"merged": true,
	}, adapter.Version)
	if err != nil {
		return nil, err
	}
	return map[string]any{
		"adapterId": adapter.ID,
		"modelId":   model.ID,
		"merged":    true,
		"queued":    false,
		"record":    patchedAdapter,
		"model":     patchedModel,
	}, nil
}

func (m *Module) handleAdaptersContinue(ctx context.Context, req ports.ActionRequest) (any, error) {
	var in struct {
		AdapterID string `json:"adapterId"`
		Type      string `json:"type"`
		Name      string `json:"name"`
	}
	if err := json.Unmarshal(req.Input, &in); err != nil || strings.TrimSpace(in.AdapterID) == "" {
		return nil, fmt.Errorf("%w: adapterId is required", domain.ErrValidation)
	}
	adapter, err := m.svc.GetRecord(ctx, req.Principal, req.DatasetID, ColAdapters, in.AdapterID)
	if err != nil {
		return nil, err
	}
	runType := strings.ToLower(strings.TrimSpace(in.Type))
	if runType == "" {
		runType = RunDPO
	}
	if runType != RunSFT && runType != RunDPO {
		return nil, fmt.Errorf("%w: type must be sft or dpo", domain.ErrValidation)
	}
	recipe := recipeFromAny(adapter.Data["recipe"])
	recipe.FromAdapterID = adapter.ID
	if recipe.FromRunID == "" {
		recipe.FromRunID = asString(adapter.Data["fromRunId"])
	}
	name := strings.TrimSpace(in.Name)
	if name == "" {
		name = runType + "-from-" + adapter.ID
	}
	payload, err := json.Marshal(map[string]any{
		"name":        name,
		"type":        runType,
		"datasetId":   asString(adapter.Data["datasetId"]),
		"evalSuiteId": asString(adapter.Data["evalSuiteId"]),
		"recipe":      recipe,
	})
	if err != nil {
		return nil, err
	}
	return m.handleRunCreate(ctx, ports.ActionRequest{
		Principal: req.Principal,
		DatasetID: req.DatasetID,
		Input:     payload,
	})
}

func (m *Module) registerTrainOutput(ctx context.Context, req ports.ActionRequest, rec domain.Record, in runReportInput, patch map[string]any) error {
	runType := asString(rec.Data["type"])
	if runType == RunMerge {
		return m.applyMergeReport(ctx, req, rec, in, patch)
	}
	if in.ArtifactPath == "" && in.AdapterPath == "" {
		return nil
	}
	embedding := runType == RunEmbedding
	adapterPath := in.AdapterPath
	if adapterPath == "" {
		adapterPath = in.ArtifactPath
	}
	recipe := recipeFromAny(rec.Data["recipe"])
	parentID := strings.TrimSpace(recipe.FromAdapterID)
	version := 1
	if parentID != "" {
		parent, err := m.svc.GetRecord(ctx, req.Principal, req.DatasetID, ColAdapters, parentID)
		if err != nil {
			return fmt.Errorf("%w: unknown fromAdapterId %s", domain.ErrNotFound, parentID)
		}
		version = int(asInt64(parent.Data["version"])) + 1
	}
	modelData := map[string]any{
		"name":           asString(rec.Data["name"]) + "-out",
		"baseModel":      rec.Data["baseModel"],
		"runId":          rec.ID,
		"datasetVersion": rec.Data["datasetVersionId"],
		"adapterPath":    adapterPath,
		"channel":        "default",
		"promoted":       false,
		"merged":         embedding,
	}
	if in.ArtifactPath != "" {
		modelData["artifactPath"] = in.ArtifactPath
	}
	if embedding {
		sum := strings.TrimSpace(in.ArtifactSHA256)
		if sum == "" {
			sum = hashArtifactFile(in.ArtifactPath)
		}
		modelData["quant"] = defaultQuant(in.Quant)
		modelData["artifactSha256"] = sum
	}
	model, err := m.svc.CreateRecord(ctx, req.Principal, req.DatasetID, ColModels, "", modelData)
	if err != nil {
		return err
	}
	patch["outputModelId"] = model.ID
	if embedding {
		return nil
	}
	adapter, err := m.svc.CreateRecord(ctx, req.Principal, req.DatasetID, ColAdapters, "", map[string]any{
		"name":            asString(rec.Data["name"]) + "-adapter",
		"version":         version,
		"baseModel":       rec.Data["baseModel"],
		"fromRunId":       rec.ID,
		"parentAdapterId": parentID,
		"modelId":         model.ID,
		"adapterPath":     adapterPath,
		"status":          AdapterStatusReady,
		"merged":          false,
		"datasetId":       rec.Data["datasetId"],
		"evalSuiteId":     rec.Data["evalSuiteId"],
		"recipe":          recipe,
	})
	if err != nil {
		return err
	}
	if _, err := m.svc.PatchRecord(ctx, req.Principal, req.DatasetID, ColModels, model.ID, map[string]any{
		"adapterId": adapter.ID,
	}, model.Version); err != nil {
		return err
	}
	patch["outputAdapterId"] = adapter.ID
	return nil
}

func (m *Module) applyMergeReport(ctx context.Context, req ports.ActionRequest, rec domain.Record, in runReportInput, patch map[string]any) error {
	if in.ArtifactPath == "" {
		return fmt.Errorf("%w: merge report requires artifactPath (Q8_0 GGUF)", domain.ErrValidation)
	}
	recipe := recipeFromAny(rec.Data["recipe"])
	adapterID := strings.TrimSpace(recipe.FromAdapterID)
	if adapterID == "" {
		adapterID = asString(rec.Data["fromAdapterId"])
	}
	if adapterID == "" {
		return fmt.Errorf("%w: merge run is missing fromAdapterId", domain.ErrValidation)
	}
	adapter, err := m.svc.GetRecord(ctx, req.Principal, req.DatasetID, ColAdapters, adapterID)
	if err != nil {
		return err
	}
	modelID := asString(adapter.Data["modelId"])
	model, err := m.svc.GetRecord(ctx, req.Principal, req.DatasetID, ColModels, modelID)
	if err != nil {
		return err
	}
	sum := strings.TrimSpace(in.ArtifactSHA256)
	if sum == "" {
		sum = hashArtifactFile(in.ArtifactPath)
	}
	if _, err := m.svc.PatchRecord(ctx, req.Principal, req.DatasetID, ColModels, model.ID, map[string]any{
		"merged":         true,
		"artifactPath":   in.ArtifactPath,
		"quant":          defaultQuant(in.Quant),
		"artifactSha256": sum,
	}, model.Version); err != nil {
		return err
	}
	if _, err := m.svc.PatchRecord(ctx, req.Principal, req.DatasetID, ColAdapters, adapter.ID, map[string]any{
		"status":      AdapterStatusMerged,
		"merged":      true,
		"mergedRunId": rec.ID,
	}, adapter.Version); err != nil {
		return err
	}
	patch["outputModelId"] = model.ID
	patch["outputAdapterId"] = adapter.ID
	return nil
}

func (m *Module) generationPromoteReady(ctx context.Context, p domain.Principal, datasetID string, rec domain.Record) error {
	if m.isEmbeddingModel(ctx, p, datasetID, rec) {
		return nil
	}
	if !asBool(rec.Data["merged"]) {
		return fmt.Errorf("%w: generation models must be merged Q8_0 via trainer.adapters.merge before promote", domain.ErrValidation)
	}
	if asString(rec.Data["quant"]) != "gguf_q8_0" {
		return fmt.Errorf("%w: generation promote requires quant gguf_q8_0", domain.ErrValidation)
	}
	return nil
}

func (m *Module) isEmbeddingModel(ctx context.Context, p domain.Principal, datasetID string, rec domain.Record) bool {
	runID := asString(rec.Data["runId"])
	if runID == "" {
		return false
	}
	run, err := m.svc.GetRecord(ctx, p, datasetID, ColRuns, runID)
	if err != nil {
		return false
	}
	return asString(run.Data["type"]) == RunEmbedding
}

func recipeFromAny(v any) Recipe {
	var r Recipe
	if v == nil {
		return r
	}
	raw, err := json.Marshal(v)
	if err != nil {
		return r
	}
	_ = json.Unmarshal(raw, &r)
	return r
}

func recipeWithFromAdapter(r Recipe, adapterID string) Recipe {
	r.FromAdapterID = adapterID
	return r
}

func stubRun(ctx context.Context, m *Module, p domain.Principal, datasetID, runID string) bool {
	if runID == "" {
		return false
	}
	run, err := m.svc.GetRecord(ctx, p, datasetID, ColRuns, runID)
	if err != nil {
		return false
	}
	recipe := recipeFromAny(run.Data["recipe"])
	if recipe.Stub {
		return true
	}
	metrics, _ := run.Data["metrics"].(map[string]any)
	return asBool(metrics["stub"])
}

func asBool(v any) bool {
	switch t := v.(type) {
	case bool:
		return t
	case string:
		return t == "true" || t == "1"
	default:
		return false
	}
}
