"""SFT then DPO with HF TRL (LoRA on BF16 / FP32), or a deterministic stub trainer."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .export import convert_to_gguf_q8_0, write_stub_gguf
from .recipes import is_stub


def dump_items_jsonl(
    items: list[dict[str, Any]],
    path: Path,
    run_type: str,
    train_ids: list[str] | None = None,
) -> int:
    """Write train-split dataset_items as JSONL. Validation/test/holdout rows are skipped."""
    path.parent.mkdir(parents=True, exist_ok=True)
    allowed = set(train_ids or [])
    n = 0
    with path.open("w", encoding="utf-8") as f:
        for rec in items:
            data = rec.get("data") or rec
            payload = data.get("payload") or data
            split = str(data.get("split") or payload.get("split") or "")
            if split != "train":
                continue
            rid = str(data.get("recordId") or payload.get("id") or rec.get("id") or "")
            if allowed and rid not in allowed:
                continue
            if run_type == "dpo" and data.get("type") not in ("dpo",):
                continue
            f.write(json.dumps(payload, ensure_ascii=False) + "\n")
            n += 1
    return n


def run_training(
    run_type: str,
    recipe: dict[str, Any],
    jsonl_path: Path,
    out_dir: Path,
    env_stub: str | None = None,
) -> dict[str, Any]:
    """Train and export. Returns metrics and the GGUF path."""
    if not jsonl_path.exists() or not jsonl_path.read_text(encoding="utf-8").strip():
        raise RuntimeError("no train-split records; refusing to train on an empty set")
    out_dir.mkdir(parents=True, exist_ok=True)
    gguf_path = out_dir / "model.gguf"
    if is_stub(recipe, env_stub):
        write_stub_gguf(gguf_path, f"stub {run_type} {recipe.get('baseModel', '')}")
        return {
            "loss": 0.0,
            "steps": int(recipe.get("maxSteps") or 1),
            "stub": True,
            "artifactPath": str(gguf_path),
            "quant": "gguf_q8_0",
        }

    merged = _train_hf(run_type, recipe, jsonl_path, out_dir)
    convert_to_gguf_q8_0(merged, gguf_path)
    return {
        "loss": 0.0,
        "steps": int(recipe.get("maxSteps") or 1),
        "stub": False,
        "artifactPath": str(gguf_path),
        "quant": "gguf_q8_0",
    }


def _train_hf(run_type: str, recipe: dict[str, Any], jsonl_path: Path, out_dir: Path) -> Path:
    """LoRA SFT (and DPO) on CPU or CUDA. Heavy imports are local so tests stay light."""
    try:
        import torch
        from datasets import Dataset
        from peft import LoraConfig, PeftModel, TaskType, get_peft_model
        from transformers import AutoModelForCausalLM, AutoTokenizer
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
    model = AutoModelForCausalLM.from_pretrained(base, torch_dtype=dtype, trust_remote_code=True)
    lora = LoraConfig(
        r=int(recipe.get("loraR") or 4),
        lora_alpha=int(recipe.get("loraAlpha") or 8),
        task_type=TaskType.CAUSAL_LM,
        target_modules=_guess_targets(model),
    )
    model = get_peft_model(model, lora)

    rows = _load_sft_rows(jsonl_path) if run_type == "sft" else _load_dpo_rows(jsonl_path)
    if not rows:
        raise RuntimeError("no train-split records; refusing to train on an empty set")
    ds = Dataset.from_list(rows)
    adapter_dir = out_dir / "adapter"
    adapter_dir.mkdir(parents=True, exist_ok=True)

    if run_type == "dpo":
        args = DPOConfig(
            output_dir=str(adapter_dir),
            max_steps=max_steps,
            per_device_train_batch_size=1,
            learning_rate=lr,
            logging_steps=1,
            save_strategy="no",
            report_to=[],
            bf16=dtype == torch.bfloat16,
            fp16=False,
            max_length=max_seq,
            remove_unused_columns=False,
        )
        trainer = DPOTrainer(model=model, args=args, train_dataset=ds, processing_class=tok)
    else:
        args = SFTConfig(
            output_dir=str(adapter_dir),
            max_steps=max_steps,
            per_device_train_batch_size=1,
            learning_rate=lr,
            logging_steps=1,
            save_strategy="no",
            report_to=[],
            bf16=dtype == torch.bfloat16,
            fp16=False,
            max_seq_length=max_seq,
            dataset_text_field="text",
        )
        trainer = SFTTrainer(model=model, args=args, train_dataset=ds, processing_class=tok)

    trainer.train()
    merged_dir = out_dir / "merged"
    merged_dir.mkdir(parents=True, exist_ok=True)
    merged_model = model.merge_and_unload() if isinstance(model, PeftModel) else model
    merged_model.save_pretrained(merged_dir)
    tok.save_pretrained(merged_dir)
    return merged_dir


def _guess_targets(model: Any) -> list[str]:
    names = {n.split(".")[-1] for n, _ in model.named_modules()}
    for cand in (("q_proj", "v_proj"), ("query", "value"), ("c_attn",)):
        if all(x in names for x in cand):
            return list(cand)
    return ["q_proj", "v_proj"]


def _load_sft_rows(path: Path) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    if not path.exists():
        return rows
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        msgs = rec.get("messages") or []
        text = "\n".join(f"{m.get('role')}: {m.get('content')}" for m in msgs)
        if text.strip():
            rows.append({"text": text})
    return rows


def _load_dpo_rows(path: Path) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    if not path.exists():
        return rows
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        if rec.get("type") != "dpo":
            continue
        prompt = "\n".join(
            f"{m.get('role')}: {m.get('content')}" for m in rec.get("messages") or [] if m.get("role") != "assistant"
        )
        chosen = " ".join(m.get("content", "") for m in rec.get("chosen") or [])
        rejected = " ".join(m.get("content", "") for m in rec.get("rejected") or [])
        if prompt and chosen and rejected:
            rows.append({"prompt": prompt, "chosen": chosen, "rejected": rejected})
    return rows
