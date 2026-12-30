// Package app wires LLM Trainer as a host: fastygo/server core, trainer module,
// REST+MCP, and an optional fastygo/core panel.
package app

import (
	"context"
	"fmt"
	"io/fs"
	"log/slog"
	"os"
	"path/filepath"
	"strings"

	"github.com/fastygo/core/meta"
	"github.com/fastygo/core/panel"
	"github.com/fastygo/llm-trainer/pkg/embedder"
	"github.com/fastygo/llm-trainer/pkg/judge"
	"github.com/fastygo/llm-trainer/pkg/langfuse"
	"github.com/fastygo/llm-trainer/pkg/trainer"
	"github.com/fastygo/server/pkg/domain"
	"github.com/fastygo/server/pkg/httpapi"
	"github.com/fastygo/server/pkg/mount"
	"github.com/fastygo/server/pkg/service"
	"github.com/fastygo/server/pkg/store/factory"
)

const Version = "0.2.0-dev"

// Runtime holds opened stores and handlers.
type Runtime struct {
	Svc     *service.CoreService
	Meta    *meta.Store
	Panel   *panel.Panel
	API     *httpapi.Handler
	Module  *trainer.Module
	Handler httpHandler
	close   []func() error
}

func (rt *Runtime) Close() error {
	for _, c := range rt.close {
		_ = c()
	}
	return nil
}

func env(key, def string) string {
	if v := strings.TrimSpace(os.Getenv(key)); v != "" {
		return v
	}
	return def
}

// DevMode is on when LLMTRAINER_ENV (or APP_ENV) is dev, development or local.
func DevMode() bool {
	v := strings.ToLower(env("LLMTRAINER_ENV", env("APP_ENV", "production")))
	return v == "dev" || v == "development" || v == "local"
}

func DataDir() string { return env("LLMTRAINER_DATA", "data") }

func ListenAddr() string { return env("LLMTRAINER_LISTEN", "127.0.0.1:8080") }

func CoreDSN(dataDir string) string {
	return env("LLMTRAINER_DSN", "sqlite://"+filepath.Join(dataDir, "trainer.db"))
}

func MetaDSN(dataDir string) string {
	if v := env("LLMTRAINER_META_DSN", ""); v != "" {
		return v
	}
	core := CoreDSN(dataDir)
	if strings.HasPrefix(core, "postgres://") || strings.HasPrefix(core, "postgresql://") {
		return core
	}
	return "sqlite://" + filepath.Join(dataDir, "panel.db")
}

func Offline() bool {
	if !DevMode() {
		return false
	}
	v := strings.ToLower(env("LLMTRAINER_OFFLINE", "1"))
	return v == "1" || v == "true" || v == "yes"
}

// TokenCredentials reads owner, worker, and agent bearer tokens from the environment.
func TokenCredentials() []httpapi.Credential {
	var creds []httpapi.Credential
	if tok := env("LLMTRAINER_OWNER_TOKEN", ""); tok != "" {
		creds = append(creds, httpapi.Credential{
			Token:     tok,
			ID:        "owner",
			MCPAccess: true,
			Grants:    []domain.Grant{{Dataset: domain.AllDatasets, Role: domain.RoleAdmin, PII: true}},
		})
	}
	if tok := env("LLMTRAINER_WORKER_TOKEN", ""); tok != "" {
		creds = append(creds, httpapi.Credential{
			Token:  tok,
			ID:     "worker",
			Grants: []domain.Grant{{Dataset: domain.AllDatasets, Role: domain.RoleWrite}},
		})
	}
	if tok := env("LLMTRAINER_AGENT_TOKEN", ""); tok != "" {
		creds = append(creds, httpapi.Credential{
			Token:  tok,
			ID:     "agent",
			Grants: []domain.Grant{{Dataset: domain.AllDatasets, Role: domain.RoleWrite}},
		})
	}
	return creds
}

// RequireServeAuth fails closed in production when the owner token is missing.
func RequireServeAuth() error {
	if Offline() {
		return nil
	}
	if env("LLMTRAINER_OWNER_TOKEN", "") == "" {
		return fmt.Errorf("production requires LLMTRAINER_OWNER_TOKEN (set LLMTRAINER_ENV=dev and LLMTRAINER_OFFLINE=1 only for local labs)")
	}
	return nil
}

// OpenStores opens the core store and registers the trainer module.
func OpenStores(ctx context.Context) (*Runtime, error) {
	dataDir := DataDir()
	if err := os.MkdirAll(dataDir, 0o750); err != nil {
		return nil, err
	}
	st, err := factory.Open(ctx, CoreDSN(dataDir))
	if err != nil {
		return nil, err
	}
	svc := service.NewCoreService(st, st, st, st, st)
	var j judge.Judge = judge.Stub{}
	if strings.TrimSpace(os.Getenv("CLOUDRU_API_KEY")) != "" && env("LLMTRAINER_JUDGE", "stub") == "gigachat" {
		j = judge.NewGigaChat()
	}
	mod := trainer.NewModule(svc, j)
	mod.SetBundleRoot(filepath.Join(dataDir, "bundles"))
	workerRoot := env("LLMTRAINER_WORKER_ROOT", "worker")
	mod.SetEncoder(embedder.Python{Bin: env("LLMTRAINER_PYTHON", "python3"), WorkerRoot: workerRoot})
	// LANGFUSE_HOST must be the self-hosted origin (https://langfuse.example.internal in docs). Never Langfuse Cloud.
	if host := strings.TrimSpace(os.Getenv("LANGFUSE_HOST")); host != "" {
		mod.SetLangfuse(&langfuse.Client{
			BaseURL:   strings.TrimRight(host, "/"),
			PublicKey: strings.TrimSpace(os.Getenv("LANGFUSE_PUBLIC_KEY")),
			SecretKey: strings.TrimSpace(os.Getenv("LANGFUSE_SECRET_KEY")),
		})
	}
	if err := svc.RegisterModule(mod); err != nil {
		st.Close()
		return nil, err
	}
	return &Runtime{Svc: svc, Module: mod, close: []func() error{st.Close}}, nil
}

// Open seeds, mounts, and builds HTTP handlers.
func Open(ctx context.Context, ui fs.FS) (*Runtime, error) {
	rt, err := OpenStores(ctx)
	if err != nil {
		return nil, err
	}
	if err := Seed(ctx, rt.Svc); err != nil {
		rt.Close()
		return nil, fmt.Errorf("seed: %w", err)
	}
	if err := MountTrainer(ctx, rt.Svc); err != nil {
		rt.Close()
		return nil, fmt.Errorf("mount: %w", err)
	}
	if err := mount.CheckMounts(ctx, rt.Svc); err != nil {
		rt.Close()
		return nil, err
	}
	rt.Svc.RequireMounts()
	if err := EnsureDefaultEvalSuite(ctx, rt.Svc); err != nil {
		rt.Close()
		return nil, fmt.Errorf("seed eval suite: %w", err)
	}

	rt.API = httpapi.NewHandler(rt.Svc, httpapi.Config{
		BasePath:    "/api/v1",
		OfflineMode: Offline(),
		Credentials: TokenCredentials(),
	})

	m, err := meta.OpenDSN(ctx, MetaDSN(DataDir()))
	if err != nil {
		slog.Warn("panel metadata store unavailable; serving API/MCP only", "err", err)
	} else {
		rt.Meta = m
		rt.close = append(rt.close, m.Close)
		cfg := panel.Config{
			Path:    env("LLMTRAINER_PATH", "/admin"),
			Brand:   env("LLMTRAINER_BRAND", "LLM Trainer"),
			Dev:     DevMode(),
			UI:      ui,
			DataDir: DataDir(),
			Version: Version,
		}
		rt.Panel = panel.New(rt.Svc, rt.Meta, cfg)
		registerPanelRoutes(rt)
		if err := rt.Panel.SeedRoles(ctx); err != nil {
			rt.Close()
			return nil, err
		}
	}

	rt.Handler = httpHandler{API: rt.API, Panel: rt.Panel, Console: newConsole(ui)}
	return rt, nil
}

// MountTrainer mounts the trainer module on every compatible dataset.
func MountTrainer(ctx context.Context, svc *service.CoreService) error {
	missing, err := svc.MissingMounts(ctx)
	if err != nil {
		return err
	}
	mounts := map[string][]string{}
	for _, m := range missing {
		if m.Module == "trainer" {
			mounts[m.DatasetID] = append(mounts[m.DatasetID], "trainer")
		}
	}
	if len(mounts) == 0 {
		return nil
	}
	return mount.MountModules(ctx, svc, mounts)
}
