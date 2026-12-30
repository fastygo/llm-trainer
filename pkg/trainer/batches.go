package trainer

import (
	"bufio"
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"math"
	"sort"
	"strings"
	"unicode/utf8"

	"github.com/fastygo/llm-trainer/pkg/judge"
	"github.com/fastygo/llm-trainer/pkg/record"
	"github.com/fastygo/server/pkg/domain"
	"github.com/fastygo/server/pkg/ports"
)

const (
	// DefaultSampleRate is the owner-review sample of judge-passed items.
	DefaultSampleRate = 0.10
	MinSampleRate     = 0.05
	MaxSampleRate     = 0.10
	// DefaultErrorThreshold fails the whole batch when sampled rejects exceed this.
	DefaultErrorThreshold = 0.05
	qualityRejectBelow    = 0.30
	qualityDisputeBelow   = 0.70
	defaultBatchJudge     = "stub"

	BatchPendingReview = "pending_review"
	BatchAccepted      = "accepted"
	BatchNeedsRework   = "needs_rework"

	ReviewPending     = "pending"
	ReviewApproved    = "approved"
	ReviewRejected    = "rejected"
	ReviewDisputed    = "disputed"
	ReviewNeedsRework = "needs_rework"
)

func (m *Module) handleBatchesCreate(ctx context.Context, req ports.ActionRequest) (any, error) {
	var in struct {
		DatasetID      string  `json:"datasetId"`
		JSONL          string  `json:"jsonl"`
		CreateDataset  bool    `json:"createDataset"`
		Name           string  `json:"name"`
		SampleRate     float64 `json:"sampleRate"`
		Seed           int64   `json:"seed"`
		ErrorThreshold float64 `json:"errorThreshold"`
		JudgeModel     string  `json:"judgeModel"`
	}
	if err := json.Unmarshal(req.Input, &in); err != nil {
		return nil, fmt.Errorf("%w: invalid batches.create payload", domain.ErrValidation)
	}
	if strings.TrimSpace(in.JSONL) == "" {
		return nil, fmt.Errorf("%w: jsonl is required", domain.ErrValidation)
	}
	dsID := strings.TrimSpace(in.DatasetID)
	if dsID == "" {
		return nil, fmt.Errorf("%w: datasetId is required", domain.ErrValidation)
	}
	rate := in.SampleRate
	if rate <= 0 {
		rate = DefaultSampleRate
	}
	if rate < MinSampleRate || rate > MaxSampleRate {
		return nil, fmt.Errorf("%w: sampleRate must be between %.2f and %.2f", domain.ErrValidation, MinSampleRate, MaxSampleRate)
	}
	threshold := in.ErrorThreshold
	if threshold <= 0 {
		threshold = DefaultErrorThreshold
	}
	seed := in.Seed
	if seed == 0 {
		seed = 1
	}
	judgeModel := strings.TrimSpace(in.JudgeModel)
	if judgeModel == "" {
		judgeModel = defaultBatchJudge
	}

	if _, err := m.svc.GetRecord(ctx, req.Principal, req.DatasetID, ColDatasets, dsID); err != nil {
		if !in.CreateDataset {
			return nil, fmt.Errorf("%w: unknown training dataset %q (pass createDataset:true to create it)", domain.ErrNotFound, dsID)
		}
		name := in.Name
		if name == "" {
			name = dsID
		}
		if _, err := m.svc.CreateRecord(ctx, req.Principal, req.DatasetID, ColDatasets, dsID, map[string]any{
			"name": name, "status": "draft", "itemCount": 0,
		}); err != nil {
			return nil, err
		}
	}

	existing, err := m.queryAll(ctx, req.Principal, req.DatasetID, ColDatasetItems, map[string]string{"datasetId": dsID})
	if err != nil {
		return nil, err
	}
	seen := map[string]bool{}
	for _, rec := range existing {
		if id := asString(rec.Data["recordId"]); id != "" {
			seen[id] = true
		}
	}

	batchName := strings.TrimSpace(in.Name)
	if batchName == "" {
		batchName = "batch-" + dsID
	}
	batch, err := m.svc.CreateRecord(ctx, req.Principal, req.DatasetID, ColReviewBatches, "", map[string]any{
		"name":           batchName,
		"datasetId":      dsID,
		"status":         BatchPendingReview,
		"sampleRate":     rate,
		"sampleSeed":     seed,
		"errorThreshold": threshold,
		"judgeModel":     judgeModel,
		"itemIds":        []string{},
		"sampledIds":     []string{},
	})
	if err != nil {
		return nil, err
	}

	scanner := bufio.NewScanner(bytes.NewReader([]byte(in.JSONL)))
	scanner.Buffer(make([]byte, 0, 64*1024), 4<<20)
	lineNo := 0
	batchSeen := map[string]bool{}
	var issues []record.Issue
	var stored []domain.Record
	rejectedLines := 0
	for scanner.Scan() {
		lineNo++
		line := bytes.TrimSpace(scanner.Bytes())
		if len(line) == 0 {
			continue
		}
		rec, verr := record.ValidateJSON(line)
		if verr != nil {
			rejectedLines++
			issues = append(issues, record.Issue{Line: lineNo, ID: rec.ID, Reason: verr.Error()})
			continue
		}
		if seen[rec.ID] || batchSeen[rec.ID] {
			rejectedLines++
			issues = append(issues, record.Issue{Line: lineNo, ID: rec.ID, Reason: "duplicate record id in dataset"})
			continue
		}
		batchSeen[rec.ID] = true
		if rec.Split == "" {
			rec.Split = defaultSplit
		}
		data := itemData(dsID, rec)
		data["batchId"] = batch.ID
		data["reviewStatus"] = ReviewPending
		data["sampled"] = false
		created, cerr := m.svc.CreateRecord(ctx, req.Principal, req.DatasetID, ColDatasetItems, rec.ID, data)
		if cerr != nil {
			rejectedLines++
			issues = append(issues, record.Issue{Line: lineNo, ID: rec.ID, Reason: cerr.Error()})
			continue
		}
		stored = append(stored, created)
	}
	if err := scanner.Err(); err != nil {
		return nil, fmt.Errorf("%w: failed to read JSONL: %v", domain.ErrValidation, err)
	}
	if len(stored) == 0 {
		return nil, fmt.Errorf("%w: batch has no accepted records", domain.ErrValidation)
	}

	var passedIDs, disputedIDs, autoRejectIDs []string
	itemIDs := make([]string, 0, len(stored))
	for _, rec := range stored {
		itemIDs = append(itemIDs, rec.ID)
		score, reason := qualityScore(rec)
		patch := map[string]any{
			"judgeScore": score,
			"judgeModel": judgeModel,
		}
		switch {
		case score < qualityRejectBelow:
			patch["reviewStatus"] = ReviewRejected
			autoRejectIDs = append(autoRejectIDs, rec.ID)
		case score < qualityDisputeBelow:
			patch["reviewStatus"] = ReviewDisputed
			disputedIDs = append(disputedIDs, rec.ID)
		default:
			patch["reviewStatus"] = ReviewPending
			passedIDs = append(passedIDs, rec.ID)
		}
		_ = reason
		if _, err := m.svc.PatchRecord(ctx, req.Principal, req.DatasetID, ColDatasetItems, rec.ID, patch, rec.Version); err != nil {
			return nil, err
		}
	}

	sampled := unionIDs(sampleIDs(passedIDs, seed, rate), disputedIDs)
	for _, id := range sampled {
		item, gerr := m.svc.GetRecord(ctx, req.Principal, req.DatasetID, ColDatasetItems, id)
		if gerr != nil {
			return nil, gerr
		}
		if _, err := m.svc.PatchRecord(ctx, req.Principal, req.DatasetID, ColDatasetItems, id, map[string]any{
			"sampled": true,
		}, item.Version); err != nil {
			return nil, err
		}
	}

	patched, err := m.svc.PatchRecord(ctx, req.Principal, req.DatasetID, ColReviewBatches, batch.ID, map[string]any{
		"itemIds":    itemIDs,
		"sampledIds": sampled,
		"passed":     len(passedIDs),
		"rejected":   len(autoRejectIDs),
		"disputed":   len(disputedIDs),
	}, batch.Version)
	if err != nil {
		return nil, err
	}
	return map[string]any{
		"record":        patched,
		"batchId":       patched.ID,
		"accepted":      len(stored),
		"rejectedLines": rejectedLines,
		"passed":        len(passedIDs),
		"autoRejected":  len(autoRejectIDs),
		"disputed":      len(disputedIDs),
		"sampled":       len(sampled),
		"issues":        issues,
		"message":       "Batch scored. Owner reviews the sample, then trainer.batches.accept (owner-only).",
	}, nil
}

func (m *Module) handleBatchesQueue(ctx context.Context, req ports.ActionRequest) (any, error) {
	var in struct {
		BatchID string `json:"batchId"`
	}
	if err := json.Unmarshal(req.Input, &in); err != nil || strings.TrimSpace(in.BatchID) == "" {
		return nil, fmt.Errorf("%w: batchId is required", domain.ErrValidation)
	}
	batch, err := m.svc.GetRecord(ctx, req.Principal, req.DatasetID, ColReviewBatches, in.BatchID)
	if err != nil {
		return nil, err
	}
	var pending []map[string]any
	for _, id := range stringSlice(batch.Data["sampledIds"]) {
		item, gerr := m.svc.GetRecord(ctx, req.Principal, req.DatasetID, ColDatasetItems, id)
		if gerr != nil {
			return nil, gerr
		}
		if asString(item.Data["humanVerdict"]) != "" {
			continue
		}
		pending = append(pending, map[string]any{
			"itemId":       item.ID,
			"recordId":     item.Data["recordId"],
			"reviewStatus": item.Data["reviewStatus"],
			"judgeScore":   item.Data["judgeScore"],
			"sampled":      true,
		})
	}
	if pending == nil {
		pending = []map[string]any{}
	}
	return map[string]any{
		"batchId": in.BatchID,
		"status":  batch.Data["status"],
		"pending": pending,
		"count":   len(pending),
	}, nil
}

func (m *Module) handleBatchesReview(ctx context.Context, req ports.ActionRequest) (any, error) {
	var in struct {
		BatchID string `json:"batchId"`
		ItemID  string `json:"itemId"`
		Verdict string `json:"verdict"`
	}
	if err := json.Unmarshal(req.Input, &in); err != nil {
		return nil, fmt.Errorf("%w: invalid batches.review payload", domain.ErrValidation)
	}
	if strings.TrimSpace(in.BatchID) == "" || strings.TrimSpace(in.ItemID) == "" {
		return nil, fmt.Errorf("%w: batchId and itemId are required", domain.ErrValidation)
	}
	verdict := strings.ToLower(strings.TrimSpace(in.Verdict))
	if verdict != "accept" && verdict != "reject" {
		return nil, fmt.Errorf("%w: verdict must be accept or reject", domain.ErrValidation)
	}
	batch, err := m.svc.GetRecord(ctx, req.Principal, req.DatasetID, ColReviewBatches, in.BatchID)
	if err != nil {
		return nil, err
	}
	if asString(batch.Data["status"]) != BatchPendingReview {
		return nil, fmt.Errorf("%w: batch %s is %s", domain.ErrValidation, in.BatchID, batch.Data["status"])
	}
	item, err := m.svc.GetRecord(ctx, req.Principal, req.DatasetID, ColDatasetItems, in.ItemID)
	if err != nil {
		return nil, err
	}
	if asString(item.Data["batchId"]) != in.BatchID {
		return nil, fmt.Errorf("%w: item %s is not in batch %s", domain.ErrValidation, in.ItemID, in.BatchID)
	}
	if !asBool(item.Data["sampled"]) {
		return nil, fmt.Errorf("%w: item %s was not sampled", domain.ErrValidation, in.ItemID)
	}
	out, err := m.svc.PatchRecord(ctx, req.Principal, req.DatasetID, ColDatasetItems, item.ID, map[string]any{
		"humanVerdict": verdict,
	}, item.Version)
	if err != nil {
		return nil, err
	}
	return map[string]any{"record": out, "verdict": verdict}, nil
}

func (m *Module) handleBatchesAccept(ctx context.Context, req ports.ActionRequest) (any, error) {
	var in struct {
		BatchID string `json:"batchId"`
	}
	if err := json.Unmarshal(req.Input, &in); err != nil || strings.TrimSpace(in.BatchID) == "" {
		return nil, fmt.Errorf("%w: batchId is required", domain.ErrValidation)
	}
	batch, err := m.svc.GetRecord(ctx, req.Principal, req.DatasetID, ColReviewBatches, in.BatchID)
	if err != nil {
		return nil, err
	}
	if asString(batch.Data["status"]) != BatchPendingReview {
		return nil, fmt.Errorf("%w: batch %s is %s, not pending_review", domain.ErrValidation, in.BatchID, batch.Data["status"])
	}
	sampledIDs := stringSlice(batch.Data["sampledIds"])
	rejects := 0
	for _, id := range sampledIDs {
		item, gerr := m.svc.GetRecord(ctx, req.Principal, req.DatasetID, ColDatasetItems, id)
		if gerr != nil {
			return nil, gerr
		}
		v := asString(item.Data["humanVerdict"])
		if v == "" {
			return nil, fmt.Errorf("%w: sampled item %s still needs a human verdict", domain.ErrValidation, id)
		}
		if v == "reject" {
			rejects++
		}
	}
	rate := 0.0
	if len(sampledIDs) > 0 {
		rate = float64(rejects) / float64(len(sampledIDs))
	}
	threshold := asFloat64(batch.Data["errorThreshold"])
	if threshold <= 0 {
		threshold = DefaultErrorThreshold
	}
	if rate > threshold {
		if _, err := m.svc.PatchRecord(ctx, req.Principal, req.DatasetID, ColReviewBatches, batch.ID, map[string]any{
			"status":    BatchNeedsRework,
			"errorRate": rate,
		}, batch.Version); err != nil {
			return nil, err
		}
		return nil, fmt.Errorf("%w: sampled error rate %.3f exceeds threshold %.3f; batch marked needs_rework", domain.ErrValidation, rate, threshold)
	}

	ownerReject := map[string]bool{}
	for _, id := range sampledIDs {
		item, _ := m.svc.GetRecord(ctx, req.Principal, req.DatasetID, ColDatasetItems, id)
		if asString(item.Data["humanVerdict"]) == "reject" {
			ownerReject[id] = true
			if _, err := m.svc.PatchRecord(ctx, req.Principal, req.DatasetID, ColDatasetItems, id, map[string]any{
				"reviewStatus": ReviewRejected,
			}, item.Version); err != nil {
				return nil, err
			}
		}
	}
	approved := 0
	for _, id := range stringSlice(batch.Data["itemIds"]) {
		if ownerReject[id] {
			continue
		}
		item, gerr := m.svc.GetRecord(ctx, req.Principal, req.DatasetID, ColDatasetItems, id)
		if gerr != nil {
			return nil, gerr
		}
		st := asString(item.Data["reviewStatus"])
		if st == ReviewRejected {
			continue
		}
		if _, err := m.svc.PatchRecord(ctx, req.Principal, req.DatasetID, ColDatasetItems, id, map[string]any{
			"reviewStatus": ReviewApproved,
		}, item.Version); err != nil {
			return nil, err
		}
		approved++
	}
	out, err := m.svc.PatchRecord(ctx, req.Principal, req.DatasetID, ColReviewBatches, batch.ID, map[string]any{
		"status":    BatchAccepted,
		"errorRate": rate,
	}, batch.Version)
	if err != nil {
		return nil, err
	}
	ver, err := m.publishDatasetVersion(ctx, req.Principal, req.DatasetID, asString(batch.Data["datasetId"]))
	if err != nil {
		return nil, err
	}
	if ver.ID != "" {
		out, err = m.svc.PatchRecord(ctx, req.Principal, req.DatasetID, ColReviewBatches, batch.ID, map[string]any{
			"versionId": ver.ID,
		}, out.Version)
		if err != nil {
			return nil, err
		}
	}
	return map[string]any{
		"record":      out,
		"approved":    approved,
		"errorRate":   rate,
		"versionId":   ver.ID,
		"versionHash": ver.Data["hash"],
	}, nil
}

func (m *Module) handleBatchesReturn(ctx context.Context, req ports.ActionRequest) (any, error) {
	var in struct {
		BatchID string `json:"batchId"`
	}
	if err := json.Unmarshal(req.Input, &in); err != nil || strings.TrimSpace(in.BatchID) == "" {
		return nil, fmt.Errorf("%w: batchId is required", domain.ErrValidation)
	}
	batch, err := m.svc.GetRecord(ctx, req.Principal, req.DatasetID, ColReviewBatches, in.BatchID)
	if err != nil {
		return nil, err
	}
	out, err := m.svc.PatchRecord(ctx, req.Principal, req.DatasetID, ColReviewBatches, batch.ID, map[string]any{
		"status": BatchNeedsRework,
	}, batch.Version)
	if err != nil {
		return nil, err
	}
	return map[string]any{"record": out}, nil
}

func (m *Module) handleBatchesCalibration(ctx context.Context, req ports.ActionRequest) (any, error) {
	var in struct {
		BatchID string `json:"batchId"`
	}
	if err := json.Unmarshal(req.Input, &in); err != nil || strings.TrimSpace(in.BatchID) == "" {
		return nil, fmt.Errorf("%w: batchId is required", domain.ErrValidation)
	}
	batch, err := m.svc.GetRecord(ctx, req.Principal, req.DatasetID, ColReviewBatches, in.BatchID)
	if err != nil {
		return nil, err
	}
	var pairs []judge.CalibrationPair
	agree, n := 0, 0
	for _, id := range stringSlice(batch.Data["sampledIds"]) {
		item, gerr := m.svc.GetRecord(ctx, req.Principal, req.DatasetID, ColDatasetItems, id)
		if gerr != nil {
			return nil, gerr
		}
		hv := asString(item.Data["humanVerdict"])
		if hv == "" {
			continue
		}
		n++
		score := asFloat64(item.Data["judgeScore"])
		human := 0.0
		if hv == "accept" {
			human = 1.0
		}
		pairs = append(pairs, judge.CalibrationPair{Axis: "batch_quality", Human: human, Model: score})
		judgePass := score >= qualityDisputeBelow
		humanPass := hv == "accept"
		if judgePass == humanPass {
			agree++
		}
	}
	rep := judge.Calibrate(pairs)
	rate := 0.0
	if n > 0 {
		rate = float64(agree) / float64(n)
	}
	return map[string]any{
		"batchId":   in.BatchID,
		"n":         n,
		"agree":     agree,
		"agreement": rate,
		"mae":       rep.MAE,
		"bias":      rep.Bias,
		"usable":    rep.Usable,
		"note":      "Agreement between the batch judge and the owner on sampled items. Human-only holdout eval is unchanged.",
	}, nil
}

func qualityScore(rec domain.Record) (float64, string) {
	text := assistantTextFromItem(rec)
	n := utf8.RuneCountInString(strings.TrimSpace(text))
	if n < 4 {
		return 0.10, "assistant content too short"
	}
	if n < 12 {
		return 0.55, "low confidence: short completion"
	}
	return 0.91, "pass"
}

func assistantTextFromItem(rec domain.Record) string {
	raw, _ := json.Marshal(rec.Data["messages"])
	var msgs []record.Message
	if json.Unmarshal(raw, &msgs) == nil {
		for i := len(msgs) - 1; i >= 0; i-- {
			if msgs[i].Role == "assistant" {
				return msgs[i].Content
			}
		}
	}
	if rec.Data["query"] != nil {
		return queryTextFromData(rec.Data["query"])
	}
	return asString(rec.Data["recordId"])
}

func sampleIDs(ids []string, seed int64, rate float64) []string {
	if len(ids) == 0 {
		return nil
	}
	sorted := append([]string(nil), ids...)
	sort.Strings(sorted)
	n := int(math.Ceil(float64(len(sorted)) * rate))
	if n < 1 {
		n = 1
	}
	if n > len(sorted) {
		n = len(sorted)
	}
	type row struct{ id, h string }
	rows := make([]row, len(sorted))
	for i, id := range sorted {
		sum := sha256.Sum256([]byte(fmt.Sprintf("%d:%s", seed, id)))
		rows[i] = row{id: id, h: hex.EncodeToString(sum[:])}
	}
	sort.Slice(rows, func(i, j int) bool { return rows[i].h < rows[j].h })
	out := make([]string, n)
	for i := 0; i < n; i++ {
		out[i] = rows[i].id
	}
	return out
}

func unionIDs(a, b []string) []string {
	seen := map[string]bool{}
	var out []string
	for _, id := range append(append([]string{}, a...), b...) {
		if id == "" || seen[id] {
			continue
		}
		seen[id] = true
		out = append(out, id)
	}
	sort.Strings(out)
	return out
}
