package app

import (
	"context"
	"io/fs"
	"log/slog"
	"net/http"
	"strings"
	"time"

	"github.com/fastygo/core/panel"
)

type httpHandler struct {
	API     http.Handler
	Panel   *panel.Panel
	Console http.Handler
}

func (h httpHandler) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	p := r.URL.Path
	if h.Panel != nil && (p == h.Panel.Path() || strings.HasPrefix(p, h.Panel.Path()+"/")) {
		h.Panel.Handler().ServeHTTP(w, r)
		return
	}
	if p == "/" || p == "/console" || p == "/console/" {
		h.Console.ServeHTTP(w, r)
		return
	}
	h.API.ServeHTTP(w, r)
}

func newConsole(ui fs.FS) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if ui != nil {
			if b, err := fs.ReadFile(ui, "console.html"); err == nil {
				w.Header().Set("Content-Type", "text/html; charset=utf-8")
				w.Header().Set("Cache-Control", "no-store")
				_, _ = w.Write(b)
				return
			}
		}
		http.Error(w, "LLM Trainer console is not embedded", http.StatusServiceUnavailable)
	})
}

// Serve starts the HTTP server until ctx is cancelled.
func Serve(ctx context.Context, h http.Handler) error {
	if err := RequireServeAuth(); err != nil {
		return err
	}
	addr := ListenAddr()
	srv := &http.Server{
		Addr:              addr,
		Handler:           h,
		ReadHeaderTimeout: 5 * time.Second,
	}
	go func() {
		<-ctx.Done()
		sh, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()
		_ = srv.Shutdown(sh)
	}()
	slog.Info("llm-trainer listening", "addr", addr, "offline", Offline(), "dev", DevMode())
	err := srv.ListenAndServe()
	if err == http.ErrServerClosed {
		return nil
	}
	return err
}
