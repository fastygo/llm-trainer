package app

import (
	"context"

	"github.com/fastygo/llm-trainer/pkg/schema"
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
