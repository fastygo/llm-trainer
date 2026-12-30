"""Worker client and stub trainer tests (stdlib only, no GPU, no HF)."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from threading import Thread
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from llm_trainer_worker.client import TrainerClient  # noqa: E402
from llm_trainer_worker.export import (  # noqa: E402
    GGUF_MAGIC,
    ONNX_SECONDARY,
    convert_to_gguf_q8_0,
    find_llama_quantize,
    huggingface_dir_for_gguf,
    llama_cpp_unavailable_reason,
    write_stub_gguf,
    write_stub_onnx,
)
from llm_trainer_worker.sft_mask import (  # noqa: E402
    MASK_ID,
    filter_ctor_kwargs,
    mask_prompt_labels,
    split_prompt_completion,
    tokenize_prompt_completion,
)
from llm_trainer_worker.embed import load_retrieval_rows  # noqa: E402
from llm_trainer_worker.recipes import (  # noqa: E402
    SMOKE_EMBEDDING_RECIPE,
    SMOKE_RECIPE,
    is_stub,
    recipe_from_run,
)
from llm_trainer_worker.train import (  # noqa: E402
    dump_items_jsonl,
    format_chat_prompt,
    merge_lora_to_q8,
    overfit_flag,
    persist_tokenizer,
    peft_adapter_load_kwargs,
    run_training,
    _metrics_from_trainer,
)


class FakeAPI(BaseHTTPRequestHandler):
    store: dict = {}

    def log_message(self, format: str, *args) -> None:  # noqa: A003
        return

    def _json(self, code: int, payload) -> None:
        raw = json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:  # noqa: N802
        self.store["auth"] = self.headers.get("Authorization")
        if self.path.endswith("/collections/dataset_items/records"):
            self._json(200, {"records": self.store.get("items", [])})
            return
        if "/collections/runs/records/" in self.path:
            run = self.store.get("running") or self.store.get("queued") or {"id": "run-1", "data": {"status": "running"}}
            self._json(200, run)
            return
        self._json(404, {"error": "not found"})

    def do_POST(self) -> None:  # noqa: N802
        self.store["auth"] = self.headers.get("Authorization")
        length = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(length) or b"{}")
        if self.path.endswith("/actions/trainer.runs.next_queued"):
            self._json(200, {"record": None})
            return
        if self.path.endswith("/actions/trainer.runs.claim"):
            run = self.store.get("queued")
            if not run:
                self._json(200, {"claimed": False, "record": None})
                return
            run["data"]["status"] = "running"
            self.store["queued"] = None
            self.store["running"] = run
            self._json(200, {"claimed": True, "record": run})
            return
        if self.path.endswith("/actions/trainer.runs.report"):
            self.store["report"] = body
            self._json(200, {"record": {"id": body.get("runId"), "data": {"status": body.get("status")}}})
            return
        self._json(404, {"error": "unknown action"})


class WorkerTests(unittest.TestCase):
    def test_smoke_recipe_is_cpu(self) -> None:
        self.assertEqual(SMOKE_RECIPE["device"], "cpu")
        self.assertFalse(SMOKE_RECIPE["stub"])
        self.assertIn("SmolLM2-135M-Instruct", SMOKE_RECIPE["baseModel"])

    def test_stub_flag(self) -> None:
        self.assertTrue(is_stub({"stub": True}, None))
        self.assertTrue(is_stub({}, "1"))
        self.assertFalse(is_stub(SMOKE_RECIPE, None))

    def test_recipe_from_run_preset_smoke(self) -> None:
        rec = {"data": {"recipe": {"preset": "smoke", "stub": True}}}
        r = recipe_from_run(rec)
        self.assertEqual(r["device"], "cpu")
        self.assertTrue(r["stub"])

    def test_metrics_prefer_train_loss_over_zero_from_summary_row(self) -> None:
        class State:
            log_history = [
                {"loss": 5.4569, "epoch": 0.25, "step": 1},
                {"loss": 5.4366, "epoch": 0.5, "step": 2},
                {"loss": 5.4363, "epoch": 0.75, "step": 3},
                {
                    "train_runtime": 0.0155,
                    "train_loss": 5.443295319875081,
                    "epoch": 0.75,
                    "step": 3,
                },
            ]
            global_step = 3

        class Trainer:
            state = State()

        metrics = _metrics_from_trainer(Trainer(), 3)
        self.assertAlmostEqual(metrics["loss"], 5.443295319875081)
        self.assertEqual(metrics["steps"], 3)

    def test_metrics_fall_back_to_last_step_loss(self) -> None:
        class State:
            log_history = [
                {"loss": 1.5, "step": 1},
                {"loss": 1.1, "step": 2},
            ]
            global_step = 2

        class Trainer:
            state = State()

        metrics = _metrics_from_trainer(Trainer(), 2)
        self.assertAlmostEqual(metrics["loss"], 1.1)
        self.assertEqual(metrics["steps"], 2)

    def test_overfit_flag(self) -> None:
        self.assertFalse(overfit_flag(0.4, 0.42, 0.2))
        self.assertTrue(overfit_flag(0.2, 0.55, 0.2))
        self.assertFalse(overfit_flag(0.0, 0.5, 0.2))

    def test_peft_adapter_reload_is_trainable(self) -> None:
        self.assertTrue(peft_adapter_load_kwargs().get("is_trainable"))

    def test_smoke_base_model_env_overrides_hub_id(self) -> None:
        rec = {
            "data": {
                "recipe": {
                    "preset": "smoke",
                    "baseModel": "HuggingFaceTB/SmolLM2-135M-Instruct",
                }
            }
        }
        with patch.dict(os.environ, {"LLMTRAINER_SMOKE_MODEL": "/tmp/smollm2"}):
            r = recipe_from_run(rec)
        self.assertEqual(r["baseModel"], "/tmp/smollm2")

    def test_stub_train_writes_gguf_marker(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            jsonl = out / "train.jsonl"
            jsonl.write_text("{}\n", encoding="utf-8")
            metrics = run_training("sft", {"stub": True, "maxSteps": 2, "baseModel": "x"}, jsonl, out)
            path = Path(metrics["artifactPath"])
            self.assertTrue(path.exists())
            self.assertTrue(path.read_bytes().startswith(GGUF_MAGIC))
            self.assertTrue(metrics["stub"])
            self.assertFalse(metrics.get("merged"))
            self.assertTrue(Path(metrics["adapterPath"]).exists())

    def test_stub_merge_writes_gguf(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            adapter = Path(tmp) / "adapter"
            adapter.mkdir()
            out = Path(tmp) / "merge"
            metrics = merge_lora_to_q8({"stub": True, "baseModel": "x"}, adapter, out)
            path = Path(metrics["artifactPath"])
            self.assertTrue(path.exists())
            self.assertTrue(path.read_bytes().startswith(GGUF_MAGIC))
            self.assertTrue(metrics["merged"])
            self.assertEqual(metrics["quant"], "gguf_q8_0")

    def test_dump_filters_embedding_retrieval(self) -> None:
        items = [
            {"data": {"type": "sft", "split": "train", "payload": {"id": "s", "type": "sft"}}},
            {
                "data": {
                    "type": "retrieval",
                    "split": "train",
                    "payload": {
                        "id": "r",
                        "type": "retrieval",
                        "query": {"text": "What is YSELF?", "generator": "human_edit"},
                        "positives": [{"text": "A personal page."}],
                        "hardNegatives": [{"text": "A chat app."}],
                    },
                }
            },
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "x.jsonl"
            n = dump_items_jsonl(items, path, "embedding")
            self.assertEqual(n, 1)
            line = json.loads(path.read_text(encoding="utf-8").splitlines()[0])
            self.assertEqual(line["id"], "r")
            self.assertEqual(line["type"], "retrieval")

    def test_load_retrieval_rows_prefixes_and_hard_negatives(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "ret.jsonl"
            path.write_text(
                json.dumps({
                    "id": "r1",
                    "type": "retrieval",
                    "query": {"text": "Q", "generator": "human_edit"},
                    "positives": [{"text": "P1"}, {"text": "P2"}],
                    "hardNegatives": [{"text": "N1"}],
                })
                + "\n",
                encoding="utf-8",
            )
            rows = load_retrieval_rows(path, {"queryPrefix": "query: ", "passagePrefix": "passage: "})
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]["anchor"], "query: Q")
            self.assertEqual(rows[0]["positive"], "passage: P1")
            self.assertEqual(rows[0]["negative_1"], "passage: N1")
            self.assertEqual(rows[1]["positive"], "passage: P2")

    def test_stub_embedding_train(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            jsonl = out / "train.jsonl"
            jsonl.write_text("{}\n", encoding="utf-8")
            metrics = run_training("embedding", {"stub": True, "maxSteps": 2, "baseModel": "x"}, jsonl, out)
            self.assertTrue(metrics["stub"])
            self.assertEqual(metrics["method"], "mnrl")
            self.assertEqual(metrics["quant"], "gguf_q8_0")
            self.assertTrue(Path(metrics["artifactPath"]).read_bytes().startswith(GGUF_MAGIC))
            self.assertTrue(metrics.get("artifactSha256"))
            self.assertTrue(Path(metrics["artifactPath"]).exists())

    def test_embedding_smoke_recipe(self) -> None:
        self.assertEqual(SMOKE_EMBEDDING_RECIPE["device"], "cpu")
        self.assertEqual(SMOKE_EMBEDDING_RECIPE["method"], "mnrl")
        self.assertIn("MiniLM", SMOKE_EMBEDDING_RECIPE["baseModel"])
        rec = {"data": {"type": "embedding", "recipe": {"preset": "smoke", "stub": True, "matryoshkaDims": [32, 64], "queryPrefix": "query: "}}}
        r = recipe_from_run(rec)
        self.assertEqual(r["method"], "mnrl")
        self.assertTrue(r["stub"])
        self.assertEqual(r["matryoshkaDims"], [32, 64])
        self.assertEqual(r["queryPrefix"], "query: ")
        self.assertTrue(r["normalize"])

    def test_dump_filters_dpo(self) -> None:
        items = [
            {"data": {"type": "sft", "datasetId": "ds", "split": "train", "payload": {"id": "s", "type": "sft"}}},
            {"data": {"type": "dpo", "datasetId": "ds", "split": "train", "payload": {"id": "d", "type": "dpo"}}},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "x.jsonl"
            n = dump_items_jsonl(items, path, "dpo")
            self.assertEqual(n, 1)
            line = json.loads(path.read_text(encoding="utf-8").splitlines()[0])
            self.assertEqual(line["id"], "d")

    def test_write_stub_onnx_and_gguf_doc(self) -> None:
        self.assertIn("optional/secondary", ONNX_SECONDARY.lower())
        self.assertIn("q8_0", ONNX_SECONDARY.lower())
        with tempfile.TemporaryDirectory() as tmp:
            p = write_stub_onnx(Path(tmp) / "m.onnx")
            self.assertTrue(p.read_bytes().startswith(b"ONNX"))

    def test_mask_prompt_tokens(self) -> None:
        labels = mask_prompt_labels([1, 2, 3, 4, 5], 3)
        self.assertEqual(labels, [MASK_ID, MASK_ID, MASK_ID, 4, 5])
        self.assertTrue(all(x == MASK_ID for x in labels[:3]))
        self.assertEqual(labels[3:], [4, 5])
        with self.assertRaises(ValueError):
            mask_prompt_labels([1, 2], 5)

    def test_filter_ctor_kwargs_drops_unknown(self) -> None:
        class Cfg:
            def __init__(self, output_dir: str, max_steps: int = 1) -> None:
                self.output_dir = output_dir
                self.max_steps = max_steps

        got = filter_ctor_kwargs(
            Cfg.__init__,
            {"output_dir": "x", "max_steps": 3, "completion_only_loss": True},
        )
        self.assertEqual(got, {"output_dir": "x", "max_steps": 3})
        self.assertNotIn("completion_only_loss", got)

    def test_tokenize_prompt_completion_masks_prompt(self) -> None:
        class Tok:
            eos_token_id = 0

            def __call__(self, text: str, add_special_tokens: bool = False) -> dict[str, list[int]]:
                return {"input_ids": [ord(c) % 40 + 1 for c in text]}

        rec = tokenize_prompt_completion(Tok(), "abc", "de", max_seq=16)
        self.assertEqual(rec["input_ids"][:3], [ord("a") % 40 + 1, ord("b") % 40 + 1, ord("c") % 40 + 1])
        self.assertEqual(rec["labels"][:3], [MASK_ID, MASK_ID, MASK_ID])
        self.assertTrue(all(x != MASK_ID for x in rec["labels"][3:]))
        self.assertEqual(rec["labels"][-1], 0)
        long_prompt = "x" * 200
        long_comp = "y" * 200
        capped = tokenize_prompt_completion(Tok(), long_prompt, long_comp, max_seq=64)
        self.assertLessEqual(len(capped["input_ids"]), 64)
        self.assertEqual(len(capped["input_ids"]), len(capped["labels"]))

    def test_persist_tokenizer_copies_sentencepiece_and_restores_max_len(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / "base"
            dest = Path(tmp) / "merged"
            base.mkdir()
            (base / "tokenizer.model").write_bytes(b"spm")
            (base / "merges.txt").write_text("a b\n", encoding="utf-8")

            class Tok:
                model_max_length = 64

                def save_pretrained(self, path: str) -> None:
                    Path(path).mkdir(parents=True, exist_ok=True)
                    (Path(path) / "tokenizer_config.json").write_text(
                        json.dumps({"model_max_length": self.model_max_length}),
                        encoding="utf-8",
                    )

            tok = Tok()
            persist_tokenizer(tok, dest, str(base), orig_max_len=8192)
            self.assertEqual(tok.model_max_length, 8192)
            self.assertEqual((dest / "tokenizer.model").read_bytes(), b"spm")
            self.assertEqual((dest / "merges.txt").read_text(encoding="utf-8"), "a b\n")
            cfg = json.loads((dest / "tokenizer_config.json").read_text(encoding="utf-8"))
            self.assertEqual(cfg["model_max_length"], 8192)

    def test_huggingface_dir_for_gguf_unwraps_sentence_transformer(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inner = root / "0_Transformer"
            inner.mkdir()
            (inner / "config.json").write_text("{}", encoding="utf-8")
            (root / "modules.json").write_text('[{"path": "0_Transformer"}]', encoding="utf-8")
            self.assertEqual(huggingface_dir_for_gguf(root), inner)

    def test_split_prompt_completion_masks_prompt_side(self) -> None:
        prompt, completion = split_prompt_completion(
            [
                {"role": "user", "content": "What is YSELF?"},
                {"role": "assistant", "content": "A personal page."},
            ],
            format_chat_prompt=format_chat_prompt,
        )
        self.assertIn("What is YSELF?", prompt)
        self.assertNotIn("A personal page.", prompt)
        self.assertEqual(completion, "A personal page.")
        # Fake token ids: prompt then completion. Labels must mask the prompt.
        fake_full = [10, 11, 12, 20, 21]
        labels = mask_prompt_labels(fake_full, 3)
        self.assertEqual(labels[:3], [MASK_ID, MASK_ID, MASK_ID])
        self.assertEqual(labels[3:], [20, 21])

    def test_llama_cpp_unavailable_reason(self) -> None:
        with patch.dict(os.environ, {"LLAMA_CPP_DIR": ""}, clear=False):
            why = llama_cpp_unavailable_reason("")
            self.assertIsNotNone(why)
            self.assertIn("unavailable", why.lower())

    def test_write_stub_gguf(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = write_stub_gguf(Path(tmp) / "m.gguf")
            self.assertTrue(p.read_bytes().startswith(GGUF_MAGIC))

    def test_chat_template_includes_rag_context(self) -> None:
        text = format_chat_prompt(
            [{"role": "user", "content": "What is YSELF?"}, {"role": "assistant", "content": "A page."}],
            context=[{"doc_id": "ux", "text": "Mine vs Everyone"}],
        )
        self.assertIn("Mine vs Everyone", text)
        self.assertIn("What is YSELF?", text)

    def test_recipe_keeps_caller_steps(self) -> None:
        rec = {"data": {"recipe": {"preset": "smoke", "maxSteps": 12, "maxSeqLen": 128, "stub": True}}}
        r = recipe_from_run(rec)
        self.assertEqual(r["maxSteps"], 12)
        self.assertEqual(r["maxSeqLen"], 128)
        self.assertTrue(r["stub"])

    def test_stub_cancel_event_stops(self) -> None:
        class Flag:
            def is_set(self) -> bool:
                return True

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            jsonl = out / "train.jsonl"
            jsonl.write_text("{}\n", encoding="utf-8")
            with self.assertRaises(RuntimeError) as ctx:
                run_training("sft", {"stub": True, "maxSteps": 2, "baseModel": "x"}, jsonl, out, cancel_event=Flag())
            self.assertIn("cancel", str(ctx.exception).lower())

    def test_empty_train_refuses(self) -> None:
        items = [
            {"data": {"type": "sft", "split": "validation", "payload": {"id": "v", "type": "sft"}}},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "x.jsonl"
            n = dump_items_jsonl(items, path, "sft")
            self.assertEqual(n, 0)
            with self.assertRaises(RuntimeError) as ctx:
                run_training("sft", {"stub": True, "maxSteps": 1, "baseModel": "x"}, path, Path(tmp) / "out")
            self.assertIn("empty", str(ctx.exception).lower())

    def test_client_sends_bearer_token(self) -> None:
        FakeAPI.store = {"queued": None, "auth": None}
        httpd = HTTPServer(("127.0.0.1", 0), FakeAPI)
        t = Thread(target=httpd.serve_forever, daemon=True)
        t.start()
        try:
            host, port = httpd.server_address
            c = TrainerClient(f"http://{host}:{port}", "trainer", token="worker-secret")
            c.next_queued()
            self.assertEqual(FakeAPI.store.get("auth"), "Bearer worker-secret")
        finally:
            httpd.shutdown()
            httpd.server_close()

    def test_export_fails_closed_without_llama(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            merged = root / "merged"
            merged.mkdir()
            (merged / "config.json").write_text("{}", encoding="utf-8")
            missing = root / "llama.cpp"
            missing.mkdir()
            (missing / "convert_hf_to_gguf.py").write_text("# placeholder\n", encoding="utf-8")
            with self.assertRaises(RuntimeError) as ctx:
                convert_to_gguf_q8_0(merged, root / "out.gguf", llama_cpp_dir=str(missing))
            self.assertIn("llama-quantize", str(ctx.exception).lower())
            self.assertIsNone(find_llama_quantize(str(missing)))
            build_bin = missing / "build" / "bin"
            build_bin.mkdir(parents=True)
            (build_bin / "llama-quantize").write_text("", encoding="utf-8")
            self.assertEqual(find_llama_quantize(str(missing)), build_bin / "llama-quantize")

    def test_client_claim_and_report(self) -> None:
        FakeAPI.store = {
            "queued": {
                "id": "run-1",
                "data": {
                    "type": "sft",
                    "status": "queued",
                    "datasetId": "ds1",
                    "recipe": {"preset": "smoke", "stub": True},
                },
            },
            "items": [],
        }
        httpd = HTTPServer(("127.0.0.1", 0), FakeAPI)
        t = Thread(target=httpd.serve_forever, daemon=True)
        t.start()
        try:
            host, port = httpd.server_address
            c = TrainerClient(f"http://{host}:{port}", "trainer")
            rec = c.claim("w1")
            self.assertIsNotNone(rec)
            self.assertEqual(rec["id"], "run-1")
            c.report("run-1", "succeeded", artifact_path="artifacts/x.gguf", actual_seconds=2)
            self.assertEqual(FakeAPI.store["report"]["status"], "succeeded")
        finally:
            httpd.shutdown()
            httpd.server_close()


if __name__ == "__main__":
    unittest.main()
