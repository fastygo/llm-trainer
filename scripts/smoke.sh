#!/usr/bin/env bash
# Local smoke: install, import sample JSONL, create+approve a stub run, run the worker once.
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$root"
export LLMTRAINER_ENV=dev
export LLMTRAINER_OFFLINE=1
export LLMTRAINER_DATA="${LLMTRAINER_DATA:-$root/data}"
export LLMTRAINER_LISTEN="${LLMTRAINER_LISTEN:-127.0.0.1:18080}"
export LLMTRAINER_STUB=1

go build -o llm-trainer ./cmd/llm-trainer
./llm-trainer install
./llm-trainer import --file testdata/sample.jsonl --dataset godudy-ds-v0

./llm-trainer serve &
pid=$!
trap 'kill $pid 2>/dev/null || true' EXIT
for i in $(seq 1 30); do
  if curl -fsS -o /dev/null "http://${LLMTRAINER_LISTEN#}/healthz" 2>/dev/null \
     || curl -fsS -o /dev/null "http://127.0.0.1:${LLMTRAINER_LISTEN##*:}/healthz"; then
    break
  fi
  sleep 0.2
done
base="http://127.0.0.1:${LLMTRAINER_LISTEN##*:}"
curl -fsS "$base/healthz" >/dev/null

created=$(curl -fsS -X POST "$base/api/v1/datasets/trainer/actions/trainer.runs.create" \
  -H 'Content-Type: application/json' \
  -d '{"type":"sft","datasetId":"godudy-ds-v0","recipe":{"preset":"smoke","stub":true}}')
python3 - <<'PY' "$created" "$base"
import json, sys, urllib.request
created = json.loads(sys.argv[1])
base = sys.argv[2]
run_id = created["record"]["id"]
assert created["record"]["data"]["status"] == "pending_approval", created
body = json.dumps({"runId": run_id}).encode()
req = urllib.request.Request(base + "/api/v1/datasets/trainer/actions/trainer.runs.approve",
                             data=body, method="POST",
                             headers={"Content-Type": "application/json"})
with urllib.request.urlopen(req) as resp:
    approved = json.loads(resp.read())
assert approved["record"]["data"]["status"] == "queued", approved
print(run_id)
PY

PYTHONPATH=worker python3 -m llm_trainer_worker --base-url "$base" --dataset trainer --once --artifacts artifacts
echo "smoke ok"
