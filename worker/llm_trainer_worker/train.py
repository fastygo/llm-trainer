"""SFT/DPO with HF TRL (LoRA) and embedding MNRL with sentence-transformers, or a stub trainer."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

from .export import convert_to_gguf_q8_0, sha256_file, write_stub_gguf, write_stub_onnx
from .sft_mask import (
    MASK_ID,
    filter_ctor_kwargs,
    split_prompt_completion,
    tokenize_prompt_completion,
)
from .recipes import is_stub

# Sidecars convert_hf_to_gguf.py may need that tok.save_pretrained can omit
# (especially tokenizer.model on SentencePiece models).
TOKENIZER_SIDECARS = (
    "tokenizer.model",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
    "special_tokens_map.json",
    "added_tokens.json",
    "chat_template.jinja",
    "chat_template.json",
    "generation_config.json",
)


def peft_adapter_load_kwargs() -> dict[str, Any]:
    """Reload a saved SFT adapter so DPO can keep training it.

    PeftModel.from_pretrained defaults to inference mode (frozen LoRA). DPO then
    fails with "element 0 of tensors does not require grad".
    """
    return {"is_trainable": True}


def dump_items_jsonl(
    items: list[dict[str, Any]],
    path: Path,
    run_type: str,
    train_ids: list[str] | None = None,
    split: str = "train",
) -> int:
    """Write dataset_items as JSONL for one split (train or validation)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    allowed = set(train_ids or [])
    n = 0
    with path.open("w", encoding="utf-8") as f:
        for rec in items:
            data = rec.get("data") or rec
            payload = data.get("payload") or data
            item_split = str(data.get("split") or payload.get("split") or "")
            if split and item_split != split:
                continue
            rid = str(data.get("recordId") or payload.get("id") or rec.get("id") or "")
            if allowed and rid not in allowed and split == "train":
                continue
            if run_type == "dpo" and data.get("type") not in ("dpo",):
                continue
            if run_type == "embedding" and data.get("type") not in ("retrieval",):
                continue
            f.write(json.dumps(payload, ensure_ascii=False) + "\n")
            n += 1
    return n


def context_text(context: Any) -> str:
    if not context:
        return ""
    bits: list[str] = []
    if isinstance(context, str):
        return context.strip()
    if isinstance(context, list):
        for item in context:
            if isinstance(item, dict):
                bits.append(str(item.get("text") or item.get("content") or item.get("doc") or ""))
            else:
                bits.append(str(item))
    elif isinstance(context, dict):
        bits.append(str(context.get("text") or context.get("content") or ""))
    return "\n".join(b for b in bits if b.strip())


def format_chat_prompt(
    messages: list[dict[str, Any]] | None,
    context: Any = None,
    tokenizer: Any = None,
    add_generation_prompt: bool = False,
) -> str:
    """Build a training prompt with optional RAG context and the model's chat template."""
    rag = context_text(context)
    turns: list[dict[str, str]] = []
    for m in messages or []:
        turns.append({"role": str(m.get("role") or "user"), "content": str(m.get("content") or "")})
    if rag:
        injected = False
        for t in turns:
            if t["role"] == "system":
                t["content"] = t["content"].rstrip() + "\n\nContext:\n" + rag
                injected = True
                break
        if not injected:
            turns.insert(0, {"role": "system", "content": "Use the following context when it is relevant.\n" + rag})
    if tokenizer is not None and hasattr(tokenizer, "apply_chat_template"):
        saved = getattr(tokenizer, "model_max_length", None)
        try:
            # Formatting must not warn/fail on model_max_length; training truncates to maxSeqLen.
            tokenizer.model_max_length = 10**9
            return tokenizer.apply_chat_template(
                turns, tokenize=False, add_generation_prompt=add_generation_prompt,
            )
        except Exception:  # noqa: BLE001 — fall back to a plain role: content transcript
            pass
        finally:
            if saved is not None:
                tokenizer.model_max_length = saved
    text = "\n".join(f"{t['role']}: {t['content']}" for t in turns if t["content"].strip())
    if add_generation_prompt:
        text = text + "\nassistant: "
    return text


def run_training(
    run_type: str,
    recipe: dict[str, Any],
    jsonl_path: Path,
    out_dir: Path,
    env_stub: str | None = None,
    val_jsonl_path: Path | None = None,
    from_adapter: Path | None = None,
    cancel_event: Any = None,
) -> dict[str, Any]:
    """Train and export. Returns metrics and the GGUF path."""
    if not jsonl_path.exists() or not jsonl_path.read_text(encoding="utf-8").strip():
        raise RuntimeError("no train-split records; refusing to train on an empty set")
    out_dir.mkdir(parents=True, exist_ok=True)
    gguf_path = out_dir / "model.gguf"
    adapter_dir = out_dir / "adapter"
    if is_stub(recipe, env_stub):
        if cancel_event is not None and getattr(cancel_event, "is_set", lambda: False)():
            raise RuntimeError("run cancelled")
        adapter_dir.mkdir(parents=True, exist_ok=True)
        (adapter_dir / "stub.txt").write_text("stub adapter\n", encoding="utf-8")
        if run_type == "embedding":
            write_stub_gguf(gguf_path, f"stub embedding {recipe.get('baseModel', '')}")
            onnx_path = write_stub_onnx(out_dir / "model.onnx", f"stub embedding {recipe.get('baseModel', '')}")
            return {
                "loss": 0.0,
                "steps": int(recipe.get("maxSteps") or 1),
                "stub": True,
                "artifactPath": str(gguf_path),
                "adapterPath": str(adapter_dir),
                "quant": "gguf_q8_0",
                "artifactSha256": sha256_file(gguf_path),
                "onnxPath": str(onnx_path),
                "method": "mnrl",
            }
        write_stub_gguf(gguf_path, f"stub {run_type} {recipe.get('baseModel', '')}")
        return {
            "loss": 0.0,
            "eval_loss": 0.0,
            "steps": int(recipe.get("maxSteps") or 1),
            "stub": True,
            "merged": False,
            "overfit": False,
            "artifactPath": str(gguf_path),
            "adapterPath": str(adapter_dir),
            "quant": "gguf_q8_0",
            "artifactSha256": sha256_file(gguf_path),
        }

    if run_type == "embedding":
        from .embed import train_embedding

        return train_embedding(
            recipe, jsonl_path, out_dir,
            val_jsonl_path=val_jsonl_path,
            cancel_event=cancel_event,
        )

    _, adapter_dir, metrics = _train_hf(
        run_type, recipe, jsonl_path, out_dir,
        val_jsonl_path=val_jsonl_path,
        from_adapter=from_adapter,
        cancel_event=cancel_event,
    )
    metrics.update({
        "stub": False,
        "adapterPath": str(adapter_dir),
        "merged": False,
    })
    return metrics


def _train_hf(
    run_type: str,
    recipe: dict[str, Any],
    jsonl_path: Path,
    out_dir: Path,
    val_jsonl_path: Path | None = None,
    from_adapter: Path | None = None,
    cancel_event: Any = None,
) -> tuple[Path, Path, dict[str, Any]]:
    """LoRA SFT (and DPO) on CPU or CUDA. Heavy imports are local so tests stay light."""
    try:
        import torch
        from datasets import Dataset
        from peft import LoraConfig, PeftModel, TaskType, get_peft_model
        from transformers import AutoModelForCausalLM, AutoTokenizer, DataCollatorForSeq2Seq, TrainerCallback
        from trl import DPOConfig, DPOTrainer, SFTConfig, SFTTrainer
    except ImportError as exc:
        raise RuntimeError(
            "training extras are not installed; pip install -r worker/requirements-train.txt "
            "or set LLMTRAINER_STUB=1 for the CPU stub"
        ) from exc

    base = str(recipe.get("baseModel") or "")
    device = str(recipe.get("device") or "cpu")
    max_steps = int(recipe.get("maxSteps") or 3)
    max_seq = int(recipe.get("maxSeqLen") or 64)
    lr = float(recipe.get("learningRate") or 2e-4)
    dtype = torch.float32 if device == "cpu" or recipe.get("precision") == "fp32" else torch.bfloat16

    tok = AutoTokenizer.from_pretrained(base, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token or tok.unk_token
    orig_max_len = getattr(tok, "model_max_length", None)
    model = AutoModelForCausalLM.from_pretrained(base, torch_dtype=dtype, trust_remote_code=True)
    pos = int(getattr(model.config, "max_position_embeddings", 0) or 0)
    if pos > 0:
        max_seq = min(max_seq, pos)
    # Do not persist tok.model_max_length = max_seq: convert_hf_to_gguf.py
    # tokenizes a long BPE probe string and warns (431 > 64). Training truncates
    # via tokenize_prompt_completion / DPOConfig.max_length.
    if from_adapter and Path(from_adapter).exists():
        model = PeftModel.from_pretrained(model, str(from_adapter), **peft_adapter_load_kwargs())
        model.train()
    else:
        if run_type == "dpo" and (recipe.get("fromRunId") or recipe.get("fromAdapterId")):
            raise RuntimeError("dpo fromAdapterId/fromRunId adapter was not found at " + str(from_adapter or ""))
        lora = LoraConfig(
            r=int(recipe.get("loraR") or 4),
            lora_alpha=int(recipe.get("loraAlpha") or 8),
            task_type=TaskType.CAUSAL_LM,
            target_modules=_guess_targets(model),
        )
        model = get_peft_model(model, lora)

    assistant_only = recipe.get("assistantOnlyLoss", True)
    rows = _load_sft_rows(jsonl_path, tok, assistant_only=assistant_only) if run_type == "sft" else _load_dpo_rows(jsonl_path, tok)
    if not rows:
        raise RuntimeError("no train-split records; refusing to train on an empty set")
    tokenized = False
    if run_type == "sft" and assistant_only:
        ds = Dataset.from_list(_tokenize_sft_rows(rows, tok, max_seq))
        tokenized = True
    else:
        ds = Dataset.from_list(rows)
    eval_ds = None
    if run_type == "sft" and val_jsonl_path and val_jsonl_path.exists() and val_jsonl_path.read_text(encoding="utf-8").strip():
        val_rows = _load_sft_rows(val_jsonl_path, tok, assistant_only=assistant_only)
        if val_rows:
            if tokenized:
                eval_ds = Dataset.from_list(_tokenize_sft_rows(val_rows, tok, max_seq))
            else:
                eval_ds = Dataset.from_list(val_rows)
    adapter_dir = out_dir / "adapter"
    adapter_dir.mkdir(parents=True, exist_ok=True)

    callbacks: list[Any] = []
    if cancel_event is not None:

        class _Cancel(TrainerCallback):  # type: ignore[misc]
            def on_step_end(self, args, state, control, **kwargs):  # noqa: ANN001, ANN003
                if cancel_event.is_set():
                    control.should_training_stop = True
                    raise RuntimeError("run cancelled")
                return control

        callbacks.append(_Cancel())

    eval_kwargs: dict[str, Any] = {}
    if eval_ds is not None:
        eval_kwargs = {
            "eval_strategy": "steps",
            "eval_steps": 1,
            "load_best_model_at_end": True,
            "metric_for_best_model": "eval_loss",
            "greater_is_better": False,
            "save_strategy": "steps",
            "save_steps": 1,
            "save_total_limit": 1,
        }
        patience = int(recipe.get("earlyStoppingPatience") or 2)
        if patience > 0:
            from transformers import EarlyStoppingCallback
            callbacks.append(EarlyStoppingCallback(early_stopping_patience=patience))

    if run_type == "dpo":
        args = DPOConfig(
            output_dir=str(adapter_dir),
            max_steps=max_steps,
            per_device_train_batch_size=1,
            learning_rate=lr,
            logging_steps=1,
            save_strategy=eval_kwargs.get("save_strategy", "no"),
            report_to=[],
            bf16=dtype == torch.bfloat16,
            fp16=False,
            max_length=max_seq,
            max_prompt_length=max(16, max_seq // 2),
            remove_unused_columns=False,
            **{k: v for k, v in eval_kwargs.items() if k != "save_strategy"},
        )
        trainer = DPOTrainer(
            **_trainer_init_kwargs(
                DPOTrainer,
                model=model, args=args, train_dataset=ds, eval_dataset=eval_ds,
                processing_class=tok, tokenizer=tok, callbacks=callbacks or None,
            )
        )
    else:
        sft_kwargs: dict[str, Any] = {
            "output_dir": str(adapter_dir),
            "max_steps": max_steps,
            "per_device_train_batch_size": 1,
            "learning_rate": lr,
            "logging_steps": 1,
            "save_strategy": eval_kwargs.get("save_strategy", "no"),
            "report_to": [],
            "bf16": dtype == torch.bfloat16,
            "fp16": False,
            "max_seq_length": max_seq,
            "packing": False,
            "remove_unused_columns": False,
        }
        # TRL 0.13 has no completion_only_loss; we pre-tokenize with labels=-100.
        if not tokenized:
            sft_kwargs["dataset_text_field"] = "text"
        sft_kwargs.update({k: v for k, v in eval_kwargs.items() if k != "save_strategy"})
        args = SFTConfig(**filter_ctor_kwargs(SFTConfig.__init__, sft_kwargs))
        extra: dict[str, Any] = {}
        if tokenized:
            extra["data_collator"] = DataCollatorForSeq2Seq(
                tokenizer=tok, padding=True, label_pad_token_id=MASK_ID,
            )
        trainer = SFTTrainer(
            **_trainer_init_kwargs(
                SFTTrainer,
                model=model, args=args, train_dataset=ds, eval_dataset=eval_ds,
                processing_class=tok, tokenizer=tok, callbacks=callbacks or None,
                **extra,
            )
        )

    trainer.train()
    model.save_pretrained(adapter_dir)
    persist_tokenizer(tok, adapter_dir, base, orig_max_len)
    ratio = float(recipe.get("overfitRatio") or 0.2)
    return adapter_dir, adapter_dir, _metrics_from_trainer(trainer, max_steps, overfit_ratio=ratio)


def merge_lora_to_q8(
    recipe: dict[str, Any],
    from_adapter: Path,
    out_dir: Path,
    env_stub: str | None = None,
) -> dict[str, Any]:
    """Owner-approved merge: PEFT merge_and_unload then llama.cpp Q8_0 convert."""
    out_dir.mkdir(parents=True, exist_ok=True)
    gguf_path = out_dir / "model.gguf"
    if is_stub(recipe, env_stub):
        write_stub_gguf(gguf_path, f"stub merge {recipe.get('baseModel', '')}")
        return {
            "stub": True,
            "merged": True,
            "artifactPath": str(gguf_path),
            "quant": "gguf_q8_0",
            "artifactSha256": sha256_file(gguf_path),
        }
    try:
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError(
            "training extras are not installed; pip install -r worker/requirements-train.txt"
        ) from exc
    base = str(recipe.get("baseModel") or "")
    device = str(recipe.get("device") or "cpu")
    dtype = torch.float32 if device == "cpu" or recipe.get("precision") == "fp32" else torch.bfloat16
    tok_src = str(from_adapter) if (from_adapter / "tokenizer_config.json").exists() else base
    tok = AutoTokenizer.from_pretrained(tok_src, trust_remote_code=True)
    orig_max_len = getattr(tok, "model_max_length", None)
    model = AutoModelForCausalLM.from_pretrained(base, torch_dtype=dtype, trust_remote_code=True)
    model = PeftModel.from_pretrained(model, str(from_adapter))
    merged_model = model.merge_and_unload()
    merged_dir = out_dir / "merged"
    merged_dir.mkdir(parents=True, exist_ok=True)
    merged_model.save_pretrained(merged_dir)
    persist_tokenizer(tok, merged_dir, str(from_adapter), orig_max_len)
    persist_tokenizer(tok, merged_dir, base, orig_max_len)
    convert_to_gguf_q8_0(merged_dir, gguf_path)
    return {
        "stub": False,
        "merged": True,
        "artifactPath": str(gguf_path),
        "quant": "gguf_q8_0",
        "artifactSha256": sha256_file(gguf_path),
        "adapterPath": str(from_adapter),
    }


def persist_tokenizer(tok: Any, dest: Path, base: str, orig_max_len: Any = None) -> None:
    """Save the tokenizer and copy any convert sidecars the trainer omitted.

    Restores the original model_max_length so llama.cpp's BPE probe is not
    capped at recipe maxSeqLen.
    """
    dest.mkdir(parents=True, exist_ok=True)
    if orig_max_len is not None:
        tok.model_max_length = orig_max_len
    tok.save_pretrained(dest)
    src = Path(base)
    if not src.is_dir():
        return
    for name in TOKENIZER_SIDECARS:
        sp, dp = src / name, dest / name
        if not sp.is_file():
            continue
        if not dp.exists() or name == "tokenizer.model":
            shutil.copy2(sp, dp)


def _guess_targets(model: Any) -> list[str]:
    names = {n.split(".")[-1] for n, _ in model.named_modules()}
    for cand in (("q_proj", "v_proj"), ("query", "value"), ("c_attn",)):
        if all(x in names for x in cand):
            return list(cand)
    return ["q_proj", "v_proj"]


def overfit_flag(train_loss: float, eval_loss: float, ratio: float = 0.2) -> bool:
    """True when val loss exceeds train loss by more than ratio (default 20%)."""
    if train_loss is None or eval_loss is None:
        return False
    if train_loss <= 0:
        return False
    return eval_loss > train_loss * (1.0 + ratio)


def _metrics_from_trainer(trainer: Any, max_steps: int, overfit_ratio: float = 0.2) -> dict[str, Any]:
    """Report the trainer's real train_loss (not 0.0 from a summary row that only has step)."""
    state = getattr(trainer, "state", None)
    hist = list(getattr(state, "log_history", None) or [])
    train_loss = None
    step_loss = None
    eval_loss = None
    steps = int(getattr(state, "global_step", 0) or 0) or max_steps
    for row in hist:
        if not isinstance(row, dict):
            continue
        if "eval_loss" in row:
            eval_loss = float(row["eval_loss"])
        if "train_loss" in row:
            train_loss = float(row["train_loss"])
        if "loss" in row:
            step_loss = float(row["loss"])
        if "step" in row:
            steps = int(row["step"])
    loss = train_loss if train_loss is not None else (step_loss if step_loss is not None else 0.0)
    out: dict[str, Any] = {"loss": loss, "steps": steps}
    if eval_loss is not None:
        out["eval_loss"] = eval_loss
        out["overfit"] = overfit_flag(loss, eval_loss, overfit_ratio)
        out["overfitRatio"] = overfit_ratio
    return out


def _trainer_init_kwargs(cls: Any, **kwargs: Any) -> dict[str, Any]:
    """Pass processing_class (TRL ≥0.12) or tokenizer (older) without unknown kwargs."""
    params = filter_ctor_kwargs(cls.__init__, kwargs)
    if "processing_class" in params and "tokenizer" in params:
        params.pop("tokenizer", None)
    return params


def _tokenize_sft_rows(rows: list[dict[str, str]], tokenizer: Any, max_seq: int) -> list[dict[str, list[int]]]:
    out: list[dict[str, list[int]]] = []
    for row in rows:
        rec = tokenize_prompt_completion(tokenizer, row["prompt"], row["completion"], max_seq)
        if any(x != MASK_ID for x in rec["labels"]):
            out.append(rec)
    if not out:
        raise RuntimeError("assistant-only SFT produced no completion tokens")
    return out


def _load_sft_rows(path: Path, tokenizer: Any = None, assistant_only: bool = True) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    if not path.exists():
        return rows
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        messages = rec.get("messages") or []
        if assistant_only:
            prompt, completion = split_prompt_completion(
                messages, rec.get("context"), tokenizer, format_chat_prompt,
            )
            if prompt.strip() and completion.strip():
                rows.append({"prompt": prompt, "completion": completion})
            continue
        text = format_chat_prompt(messages, rec.get("context"), tokenizer)
        if text.strip():
            rows.append({"text": text})
    return rows


def _load_dpo_rows(path: Path, tokenizer: Any = None) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    if not path.exists():
        return rows
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        if rec.get("type") != "dpo":
            continue
        prompt_msgs = [m for m in rec.get("messages") or [] if m.get("role") != "assistant"]
        prompt = format_chat_prompt(prompt_msgs, rec.get("context"), tokenizer)
        chosen = " ".join(m.get("content", "") for m in rec.get("chosen") or [])
        rejected = " ".join(m.get("content", "") for m in rec.get("rejected") or [])
        if prompt and chosen and rejected:
            rows.append({"prompt": prompt, "chosen": chosen, "rejected": rejected})
    return rows
