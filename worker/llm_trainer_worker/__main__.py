"""python3 -m llm_trainer_worker --base-url http://127.0.0.1:8080"""

from __future__ import annotations

import argparse
from pathlib import Path

from .client import TrainerClient
from .loop import run_once, serve_forever


def main() -> None:
    p = argparse.ArgumentParser(description="LLM Trainer Python worker")
    p.add_argument("--base-url", default="http://127.0.0.1:8080")
    p.add_argument("--dataset", default="trainer", help="fastygo/server dataset id")
    p.add_argument("--artifacts", default="artifacts")
    p.add_argument("--once", action="store_true", help="claim at most one run and exit")
    p.add_argument("--poll", type=float, default=5.0)
    p.add_argument("--token", default="", help="Bearer token (or LLMTRAINER_WORKER_TOKEN)")
    args = p.parse_args()
    client = TrainerClient(args.base_url, args.dataset, token=args.token)
    artifacts = Path(args.artifacts)
    if args.once:
        result = run_once(client, artifacts)
        if result is None:
            print("no queued run")
        else:
            print(result)
        return
    serve_forever(client, artifacts, poll_seconds=args.poll)


if __name__ == "__main__":
    main()
