package app

import "testing"

func TestOfflineOnlyInDevMode(t *testing.T) {
	t.Setenv("LLMTRAINER_ENV", "production")
	t.Setenv("LLMTRAINER_OFFLINE", "1")
	if Offline() {
		t.Fatal("offline must stay off in production even if LLMTRAINER_OFFLINE=1")
	}

	t.Setenv("LLMTRAINER_ENV", "dev")
	t.Setenv("LLMTRAINER_OFFLINE", "1")
	if !Offline() {
		t.Fatal("dev + LLMTRAINER_OFFLINE=1 must enable OfflinePrincipal")
	}

	t.Setenv("LLMTRAINER_ENV", "dev")
	t.Setenv("LLMTRAINER_OFFLINE", "0")
	if Offline() {
		t.Fatal("explicit LLMTRAINER_OFFLINE=0 must disable offline even in dev")
	}

	t.Setenv("LLMTRAINER_ENV", "")
	t.Setenv("APP_ENV", "")
	t.Setenv("LLMTRAINER_OFFLINE", "1")
	if Offline() {
		t.Fatal("default environment is production; offline must be off")
	}
}

func TestRequireOwnerTokenInProduction(t *testing.T) {
	t.Setenv("LLMTRAINER_ENV", "production")
	t.Setenv("LLMTRAINER_OFFLINE", "0")
	t.Setenv("LLMTRAINER_OWNER_TOKEN", "")
	t.Setenv("LLMTRAINER_WORKER_TOKEN", "")
	t.Setenv("LLMTRAINER_AGENT_TOKEN", "")
	if err := RequireServeAuth(); err == nil {
		t.Fatal("production serve without LLMTRAINER_OWNER_TOKEN must fail closed")
	}

	t.Setenv("LLMTRAINER_OWNER_TOKEN", "owner-secret")
	if err := RequireServeAuth(); err != nil {
		t.Fatalf("owner token should allow serve: %v", err)
	}

	t.Setenv("LLMTRAINER_ENV", "dev")
	t.Setenv("LLMTRAINER_OFFLINE", "1")
	t.Setenv("LLMTRAINER_OWNER_TOKEN", "")
	if err := RequireServeAuth(); err != nil {
		t.Fatalf("dev offline serve does not need a token: %v", err)
	}
}

func TestTokenCredentialsFromEnv(t *testing.T) {
	t.Setenv("LLMTRAINER_OWNER_TOKEN", "own")
	t.Setenv("LLMTRAINER_WORKER_TOKEN", "wrk")
	t.Setenv("LLMTRAINER_AGENT_TOKEN", "agt")
	creds := TokenCredentials()
	if len(creds) != 3 {
		t.Fatalf("expected 3 credentials, got %d", len(creds))
	}
	ids := map[string]bool{}
	for _, c := range creds {
		ids[c.ID] = true
		if c.Token == "" {
			t.Fatalf("empty token for %s", c.ID)
		}
	}
	if !ids["owner"] || !ids["worker"] || !ids["agent"] {
		t.Fatalf("ids: %v", ids)
	}
}
