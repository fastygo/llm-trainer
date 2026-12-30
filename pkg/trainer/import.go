package trainer

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"strings"

	"github.com/fastygo/llm-trainer/pkg/record"
	"github.com/fastygo/server/pkg/domain"
	"github.com/fastygo/server/pkg/ports"
)

const defaultSplit = SplitTrain

// ImportReport is the two-stage validation report (Together-style: human-readable reasons).
type ImportReport struct {
	DatasetID   string         `json:"datasetId"`
	Accepted    int            `json:"accepted"`
	Rejected    int            `json:"rejected"`
	Issues      []record.Issue `json:"issues,omitempty"`
	ItemIDs     []string       `json:"itemIds,omitempty"`
	VersionID   string         `json:"versionId,omitempty"`
	VersionHash string         `json:"versionHash,omitempty"`
}

func (m *Module) handleImportJSONL(ctx context.Context, req ports.ActionRequest) (any, error) {
	var in struct {
		DatasetID     string `json:"datasetId"`
		JSONL         string `json:"jsonl"`
		CreateDataset bool   `json:"createDataset"`
		Name          string `json:"name"`
	}
	if err := json.Unmarshal(req.Input, &in); err != nil {
		return nil, fmt.Errorf("%w: invalid import payload", domain.ErrValidation)
	}
	if strings.TrimSpace(in.JSONL) == "" {
		return nil, fmt.Errorf("%w: jsonl is required", domain.ErrValidation)
	}
	dsID := strings.TrimSpace(in.DatasetID)
	if dsID == "" {
		return nil, fmt.Errorf("%w: datasetId is required", domain.ErrValidation)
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
			"name":      name,
			"status":    "draft",
			"itemCount": 0,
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

	report := ImportReport{DatasetID: dsID}
	scanner := bufio.NewScanner(bytes.NewReader([]byte(in.JSONL)))
	scanner.Buffer(make([]byte, 0, 64*1024), 4<<20)
	lineNo := 0
	type pending struct {
		line int
		rec  record.Record
	}
	var accepted []pending
	batchSeen := map[string]bool{}
	for scanner.Scan() {
		lineNo++
		line := bytes.TrimSpace(scanner.Bytes())
		if len(line) == 0 {
			continue
		}
		rec, err := record.ValidateJSON(line)
		if err != nil {
			id := ""
			if rec.ID != "" {
				id = rec.ID
			}
			report.Rejected++
			report.Issues = append(report.Issues, record.Issue{Line: lineNo, ID: id, Reason: err.Error()})
			continue
		}
		if seen[rec.ID] || batchSeen[rec.ID] {
			report.Rejected++
			report.Issues = append(report.Issues, record.Issue{Line: lineNo, ID: rec.ID, Reason: "duplicate record id in dataset"})
			continue
		}
		batchSeen[rec.ID] = true
		accepted = append(accepted, pending{line: lineNo, rec: rec})
	}
	if err := scanner.Err(); err != nil {
		return nil, fmt.Errorf("%w: failed to read JSONL: %v", domain.ErrValidation, err)
	}

	for _, item := range accepted {
		rec := item.rec
		if rec.Split == "" {
			rec.Split = defaultSplit
		}
		data := itemData(dsID, rec)
		created, err := m.svc.CreateRecord(ctx, req.Principal, req.DatasetID, ColDatasetItems, rec.ID, data)
		if err != nil {
			report.Rejected++
			reason := err.Error()
			if strings.Contains(strings.ToLower(reason), "duplicate") || strings.Contains(strings.ToLower(reason), "already exists") {
				reason = "duplicate record id in dataset"
			}
			report.Issues = append(report.Issues, record.Issue{Line: item.line, ID: rec.ID, Reason: reason})
			continue
		}
		report.Accepted++
		report.ItemIDs = append(report.ItemIDs, created.ID)
	}

	if report.Accepted > 0 {
		ver, err := m.publishDatasetVersion(ctx, req.Principal, req.DatasetID, dsID)
		if err != nil {
			return nil, fmt.Errorf("publish dataset version: %w", err)
		}
		if ver.ID != "" {
			report.VersionID = ver.ID
			report.VersionHash = asString(ver.Data["hash"])
		}
	}
	return report, nil
}

func itemData(datasetID string, rec record.Record) map[string]any {
	data := map[string]any{
		"datasetId":  datasetID,
		"type":       rec.Type,
		"recordId":   rec.ID,
		"messages":   rec.Messages,
		"provenance": rec.Provenance,
		"payload":    rec,
	}
	if rec.Chosen != nil {
		data["chosen"] = rec.Chosen
	}
	if rec.Rejected != nil {
		data["rejected"] = rec.Rejected
	}
	if rec.Query != nil {
		data["query"] = rec.Query
		if len(rec.Messages) == 0 {
			data["messages"] = []record.Message{{Role: "user", Content: rec.Query.Text}}
		}
	}
	if rec.Positives != nil {
		data["positives"] = rec.Positives
	}
	if rec.HardNegatives != nil {
		data["hardNegatives"] = rec.HardNegatives
	}
	if rec.Signal != nil {
		data["signal"] = json.RawMessage(rec.Signal)
	}
	if rec.Source != nil {
		data["source"] = json.RawMessage(rec.Source)
	}
	if rec.Consent != nil {
		data["consent"] = json.RawMessage(rec.Consent)
	}
	if rec.Anonymization != nil {
		data["anonymization"] = json.RawMessage(rec.Anonymization)
	}
	if rec.Locale != "" {
		data["locale"] = rec.Locale
	}
	if rec.ProductArea != "" {
		data["productArea"] = rec.ProductArea
	}
	if rec.SourceTraceID != "" {
		data["sourceTraceId"] = rec.SourceTraceID
	}
	if rec.SessionID != "" {
		data["sessionId"] = rec.SessionID
	}
	split := rec.Split
	if split == "" {
		split = defaultSplit
	}
	data["split"] = split
	if rec.Review != nil {
		var review struct {
			Status string `json:"status"`
		}
		if json.Unmarshal(rec.Review, &review) == nil && review.Status != "" {
			data["reviewStatus"] = review.Status
		}
	}
	return data
}
