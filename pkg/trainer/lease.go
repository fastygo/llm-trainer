package trainer

import (
	"context"
	"crypto/rand"
	"encoding/hex"
	"fmt"
	"strings"
	"time"

	"github.com/fastygo/server/pkg/domain"
	"github.com/fastygo/server/pkg/ports"
)

func (m *Module) ttl() time.Duration {
	if m.leaseTTL > 0 {
		return m.leaseTTL
	}
	return DefaultLeaseTTL
}

func newLeaseToken() string {
	b := make([]byte, 16)
	if _, err := rand.Read(b); err != nil {
		return fmt.Sprintf("%d", time.Now().UnixNano())
	}
	return hex.EncodeToString(b)
}

func parseTime(v any) (time.Time, bool) {
	s := asString(v)
	if s == "" {
		return time.Time{}, false
	}
	t, err := time.Parse(time.RFC3339, s)
	if err != nil {
		t, err = time.Parse(time.RFC3339Nano, s)
	}
	if err != nil {
		return time.Time{}, false
	}
	return t, true
}

func (m *Module) leaseExpired(rec domain.Record) bool {
	until, ok := parseTime(rec.Data["leaseUntil"])
	if !ok {
		return false
	}
	return !until.After(m.clock())
}

func (m *Module) claimable(rec domain.Record) bool {
	st := asString(rec.Data["status"])
	if st == StatusQueued {
		return true
	}
	if st == StatusRunning && m.leaseExpired(rec) {
		return true
	}
	return false
}

func (m *Module) findClaimable(ctx context.Context, req ports.ActionRequest, runID string) (domain.Record, bool, error) {
	if strings.TrimSpace(runID) != "" {
		rec, err := m.svc.GetRecord(ctx, req.Principal, req.DatasetID, ColRuns, runID)
		if err != nil {
			return domain.Record{}, false, err
		}
		if !m.claimable(rec) {
			return rec, false, nil
		}
		return rec, true, nil
	}
	page, err := m.svc.QueryRecords(ctx, req.Principal, req.DatasetID, ColRuns, domain.Query{
		Filter: map[string]string{"status": StatusQueued},
		Limit:  20,
	})
	if err != nil {
		return domain.Record{}, false, err
	}
	for _, rec := range page.Records {
		if m.claimable(rec) {
			return rec, true, nil
		}
	}
	running, err := m.svc.QueryRecords(ctx, req.Principal, req.DatasetID, ColRuns, domain.Query{
		Filter: map[string]string{"status": StatusRunning},
		Limit:  50,
	})
	if err != nil {
		return domain.Record{}, false, err
	}
	for _, rec := range running.Records {
		if m.claimable(rec) {
			return rec, true, nil
		}
	}
	return domain.Record{}, false, nil
}

func (m *Module) holdLease(ctx context.Context, req ports.ActionRequest, rec domain.Record, worker string) (domain.Record, error) {
	token := newLeaseToken()
	until := m.clock().Add(m.ttl()).Format(time.RFC3339)
	return m.svc.PatchRecord(ctx, req.Principal, req.DatasetID, ColRuns, rec.ID, map[string]any{
		"status":     StatusRunning,
		"workerId":   worker,
		"leaseToken": token,
		"leaseUntil": until,
	}, rec.Version)
}

func leaseHolds(rec domain.Record, workerID, token string) bool {
	heldToken := asString(rec.Data["leaseToken"])
	heldWorker := asString(rec.Data["workerId"])
	if heldToken == "" && heldWorker == "" {
		return true
	}
	if token != "" && token == heldToken {
		return true
	}
	if workerID != "" && workerID == heldWorker {
		return true
	}
	return false
}

func (m *Module) listByStatus(ctx context.Context, p domain.Principal, datasetID, collection, field, value string) ([]domain.Record, error) {
	page, err := m.svc.QueryRecords(ctx, p, datasetID, collection, domain.Query{
		Filter: map[string]string{field: value},
		Limit:  500,
	})
	if err != nil {
		return nil, err
	}
	return page.Records, nil
}
