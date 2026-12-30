package trainer

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"sort"
	"strconv"
	"strings"

	"github.com/fastygo/server/pkg/domain"
	"github.com/fastygo/server/pkg/ports"
)

// DatasetVersion is an immutable snapshot of a training dataset.
type DatasetVersion struct {
	ID         string         `json:"id"`
	DatasetID  string         `json:"datasetId"`
	Version    string         `json:"version"`
	Hash       string         `json:"hash"`
	Manifest   map[string]any `json:"manifest"`
	ItemCount  int            `json:"itemCount"`
	TrainCount int            `json:"trainCount"`
	FrozenAt   string         `json:"frozenAt"`
}

func (m *Module) handleDatasetsPublish(ctx context.Context, req ports.ActionRequest) (any, error) {
	var in struct {
		DatasetID string `json:"datasetId"`
	}
	if err := json.Unmarshal(req.Input, &in); err != nil || strings.TrimSpace(in.DatasetID) == "" {
		return nil, fmt.Errorf("%w: datasetId is required", domain.ErrValidation)
	}
	ver, err := m.publishDatasetVersion(ctx, req.Principal, req.DatasetID, in.DatasetID)
	if err != nil {
		return nil, err
	}
	return map[string]any{"record": ver, "versionId": ver.ID, "hash": ver.Data["hash"]}, nil
}

func (m *Module) publishDatasetVersion(ctx context.Context, p domain.Principal, serverDataset, trainingDatasetID string) (domain.Record, error) {
	if _, err := m.svc.GetRecord(ctx, p, serverDataset, ColDatasets, trainingDatasetID); err != nil {
		return domain.Record{}, fmt.Errorf("%w: unknown training dataset %q", domain.ErrNotFound, trainingDatasetID)
	}
	items, err := m.queryAll(ctx, p, serverDataset, ColDatasetItems, map[string]string{"datasetId": trainingDatasetID})
	if err != nil {
		return domain.Record{}, err
	}
	items, err = m.versionableItems(ctx, p, serverDataset, items)
	if err != nil {
		return domain.Record{}, err
	}
	snap := snapshotItems(items)
	if snap.ItemCount == 0 {
		return domain.Record{}, nil
	}
	n := nextVersionNumber(ctx, m, p, serverDataset, trainingDatasetID)
	now := m.clock().Format("2006-01-02T15:04:05Z")
	verLabel := "v" + strconv.Itoa(n)
	rec, err := m.svc.CreateRecord(ctx, p, serverDataset, ColDatasetVersions, "", map[string]any{
		"datasetId":  trainingDatasetID,
		"version":    verLabel,
		"hash":       snap.Hash,
		"manifest":   snap.Manifest,
		"itemCount":  snap.ItemCount,
		"trainCount": snap.TrainCount,
		"frozenAt":   now,
	})
	if err != nil {
		return domain.Record{}, err
	}
	if ds, err := m.svc.GetRecord(ctx, p, serverDataset, ColDatasets, trainingDatasetID); err == nil {
		_, _ = m.svc.PatchRecord(ctx, p, serverDataset, ColDatasets, trainingDatasetID, map[string]any{
			"version":         verLabel,
			"manifest":        snap.Manifest,
			"latestVersionId": rec.ID,
			"itemCount":       snap.ItemCount,
			"status":          "published",
		}, ds.Version)
	}
	return rec, nil
}

type itemSnapshot struct {
	Hash       string
	Manifest   map[string]any
	ItemCount  int
	TrainCount int
	RecordIDs  []string
	TrainIDs   []string
}

type snapRow struct {
	RecordID      string   `json:"recordId"`
	Type          string   `json:"type"`
	Split         string   `json:"split"`
	Query         string   `json:"query,omitempty"`
	Positives     []string `json:"positives,omitempty"`
	HardNegatives []string `json:"hardNegatives,omitempty"`
}

func (m *Module) versionableItems(ctx context.Context, p domain.Principal, serverDataset string, items []domain.Record) ([]domain.Record, error) {
	accepted := map[string]bool{}
	batches, err := m.queryAll(ctx, p, serverDataset, ColReviewBatches, nil)
	if err != nil {
		return nil, err
	}
	for _, b := range batches {
		if asString(b.Data["status"]) == BatchAccepted {
			accepted[b.ID] = true
		}
	}
	out := make([]domain.Record, 0, len(items))
	for _, rec := range items {
		if asString(rec.Data["reviewStatus"]) != ReviewApproved {
			continue
		}
		bid := asString(rec.Data["batchId"])
		if bid != "" && !accepted[bid] {
			continue
		}
		out = append(out, rec)
	}
	return out, nil
}

func snapshotItems(items []domain.Record) itemSnapshot {
	rows := make([]snapRow, 0, len(items))
	ids := make([]string, 0, len(items))
	trainIDs := make([]string, 0, len(items))
	splits := map[string]int{}
	for _, rec := range items {
		id := asString(rec.Data["recordId"])
		if id == "" {
			id = rec.ID
		}
		split := asString(rec.Data["split"])
		if split == "" {
			split = SplitTrain
		}
		typ := asString(rec.Data["type"])
		row := snapRow{RecordID: id, Type: typ, Split: split}
		if typ == "retrieval" {
			row.Query = queryTextFromData(rec.Data["query"])
			if row.Query == "" {
				row.Query = queryTextFromPayload(rec.Data["payload"])
			}
			for _, p := range passagesFromData(rec.Data["positives"]) {
				row.Positives = append(row.Positives, p.Text)
			}
			for _, p := range passagesFromData(rec.Data["hardNegatives"]) {
				row.HardNegatives = append(row.HardNegatives, p.Text)
			}
		}
		rows = append(rows, row)
		ids = append(ids, id)
		splits[split]++
		if split == SplitTrain {
			trainIDs = append(trainIDs, id)
		}
	}
	sort.Slice(rows, func(i, j int) bool { return rows[i].RecordID < rows[j].RecordID })
	sort.Strings(ids)
	sort.Strings(trainIDs)
	raw, _ := json.Marshal(rows)
	sum := sha256.Sum256(raw)
	hash := hex.EncodeToString(sum[:])
	return itemSnapshot{
		Hash:       hash,
		ItemCount:  len(ids),
		TrainCount: len(trainIDs),
		RecordIDs:  ids,
		TrainIDs:   trainIDs,
		Manifest: map[string]any{
			"algorithm":  "sha256",
			"recordIds":  ids,
			"trainIds":   trainIDs,
			"itemCount":  len(ids),
			"trainCount": len(trainIDs),
			"splits":     splits,
		},
	}
}

func nextVersionNumber(ctx context.Context, m *Module, p domain.Principal, serverDataset, trainingDatasetID string) int {
	existing, err := m.queryAll(ctx, p, serverDataset, ColDatasetVersions, map[string]string{"datasetId": trainingDatasetID})
	if err != nil {
		return 1
	}
	max := 0
	for _, rec := range existing {
		label := asString(rec.Data["version"])
		n, _ := strconv.Atoi(strings.TrimPrefix(label, "v"))
		if n > max {
			max = n
		}
	}
	return max + 1
}

func (m *Module) queryAll(ctx context.Context, p domain.Principal, datasetID, collection string, filter map[string]string) ([]domain.Record, error) {
	var out []domain.Record
	cursor := ""
	for {
		page, err := m.svc.QueryRecords(ctx, p, datasetID, collection, domain.Query{
			Filter: filter,
			Limit:  1000,
			Cursor: cursor,
		})
		if err != nil {
			return nil, err
		}
		out = append(out, page.Records...)
		if page.NextCursor == "" {
			return out, nil
		}
		cursor = page.NextCursor
	}
}

func (m *Module) latestDatasetVersion(ctx context.Context, p domain.Principal, serverDataset, trainingDatasetID string) (domain.Record, error) {
	ds, err := m.svc.GetRecord(ctx, p, serverDataset, ColDatasets, trainingDatasetID)
	if err != nil {
		return domain.Record{}, err
	}
	id := asString(ds.Data["latestVersionId"])
	if id == "" {
		return domain.Record{}, fmt.Errorf("%w: dataset %q has no published version (call trainer.datasets.publish)", domain.ErrNotFound, trainingDatasetID)
	}
	return m.svc.GetRecord(ctx, p, serverDataset, ColDatasetVersions, id)
}

func trainIDsFromVersion(ver domain.Record) []string {
	man, _ := ver.Data["manifest"].(map[string]any)
	if man == nil {
		return nil
	}
	raw, ok := man["trainIds"]
	if !ok {
		raw = man["recordIds"]
	}
	return stringSlice(raw)
}

func stringSlice(v any) []string {
	switch x := v.(type) {
	case []string:
		return x
	case []any:
		out := make([]string, 0, len(x))
		for _, e := range x {
			if s := asString(e); s != "" {
				out = append(out, s)
			}
		}
		return out
	default:
		return nil
	}
}
