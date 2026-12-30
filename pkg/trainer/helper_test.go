package trainer_test

import (
	"context"
	"encoding/json"
	"testing"

	"github.com/fastygo/llm-trainer/pkg/schema"
	"github.com/fastygo/llm-trainer/pkg/trainer"
	"github.com/fastygo/server/pkg/domain"
	"github.com/fastygo/server/pkg/mount"
	"github.com/fastygo/server/pkg/service"
	"github.com/fastygo/server/pkg/store/memory"
)

const testServerDataset = "godudy"

func setup(t *testing.T) (*service.CoreService, *trainer.Module, domain.Principal) {
	t.Helper()
	ctx := context.Background()
	st := memory.NewStore()
	svc := service.NewCoreService(st, st, st, st, st)
	mod := trainer.NewModule(svc, nil)
	if err := svc.RegisterModule(mod); err != nil {
		t.Fatal(err)
	}
	admin := domain.OfflinePrincipal{}
	if _, err := svc.CreateDataset(ctx, admin, domain.Dataset{
		ID:          testServerDataset,
		Name:        "GoDudY",
		EntityModel: schema.EntityModel(),
	}); err != nil {
		t.Fatal(err)
	}
	if err := mount.MountModules(ctx, svc, map[string][]string{testServerDataset: {"trainer"}}); err != nil {
		t.Fatal(err)
	}
	svc.RequireMounts()
	return svc, mod, admin
}

func mustJSON(t *testing.T, v any) json.RawMessage {
	t.Helper()
	b, err := json.Marshal(v)
	if err != nil {
		t.Fatal(err)
	}
	return b
}
