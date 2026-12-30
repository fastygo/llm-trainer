package app

import (
	"context"
	"errors"

	"github.com/fastygo/llm-trainer/pkg/schema"
	"github.com/fastygo/llm-trainer/pkg/trainer"
	"github.com/fastygo/server/pkg/domain"
	"github.com/fastygo/server/pkg/service"
)

// Seed creates the default server dataset when it does not exist.
func Seed(ctx context.Context, svc *service.CoreService) error {
	admin := domain.OfflinePrincipal{}
	existing, err := svc.ListDatasets(ctx, admin)
	if err != nil {
		return err
	}
	for _, d := range existing {
		if d.ID == schema.DefaultDatasetID {
			return nil
		}
	}
	_, err = svc.CreateDataset(ctx, admin, domain.Dataset{
		ID:          schema.DefaultDatasetID,
		Name:        "LLM Trainer",
		EntityModel: schema.EntityModel(),
	})
	return err
}

// EnsureDefaultEvalSuite creates an active eval suite so runs.create can bind one.
func EnsureDefaultEvalSuite(ctx context.Context, svc *service.CoreService) error {
	admin := domain.OfflinePrincipal{}
	if _, err := svc.GetRecord(ctx, admin, schema.DefaultDatasetID, trainer.ColEvalSuites, "default-eval"); err == nil {
		return nil
	} else if err != nil && !errors.Is(err, domain.ErrNotFound) {
		return err
	}
	_, err := svc.CreateRecord(ctx, admin, schema.DefaultDatasetID, trainer.ColEvalSuites, "default-eval", map[string]any{
		"name": "default-eval", "status": "active",
	})
	return err
}
