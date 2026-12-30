"""Model export: GGUF Q8_0 for causal LMs, ONNX for embeddings.

GGUF is not supported for embedding models (sentence-transformers / BERT
checkpoints). Serving embeddings uses ONNX (or the saved ST directory).
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path


GGUF_MAGIC = b"GGUF"


def write_stub_gguf(path: Path, note: str = "llm-trainer stub artifact") -> Path:
    """Write a tiny file that is not a loadable model. Used by CPU stub and tests."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(GGUF_MAGIC + b"\x00\x00\x00\x03" + note.encode("utf-8"))
    return path


def find_llama_quantize(llama_cpp_dir: str) -> Path | None:
    root = Path(llama_cpp_dir)
    for cand in (
        root / "llama-quantize",
        root / "build" / "bin" / "llama-quantize",
        root / "bin" / "llama-quantize",
    ):
        if cand.exists():
            return cand
    return None


def convert_to_gguf_q8_0(merged_dir: Path, out_path: Path, llama_cpp_dir: str | None = None) -> Path:
    """Convert a merged HF directory to GGUF Q8_0. Fails closed if llama-quantize is missing."""
    llama_cpp_dir = llama_cpp_dir or os.environ.get("LLAMA_CPP_DIR", "")
    if not llama_cpp_dir:
        raise RuntimeError("LLAMA_CPP_DIR is not set; refusing to label F16 or a marker as Q8_0")
    convert = Path(llama_cpp_dir) / "convert_hf_to_gguf.py"
    if not convert.exists():
        convert = Path(llama_cpp_dir) / "convert-hf-to-gguf.py"
    if not convert.exists():
        raise RuntimeError("llama.cpp convert script not found under " + llama_cpp_dir)
    quantize = find_llama_quantize(llama_cpp_dir)
    if quantize is None:
        raise RuntimeError("llama-quantize not found (looked in llama.cpp, build/bin, bin); refusing Q8_0 export")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    f16_path = out_path.with_suffix(".f16.gguf")
    cmd = ["python3", str(convert), str(merged_dir), "--outfile", str(f16_path), "--outtype", "f16"]
    subprocess.check_call(cmd)
    subprocess.check_call([str(quantize), str(f16_path), str(out_path), "Q8_0"])
    f16_path.unlink(missing_ok=True)
    return out_path


GGUF_EMBEDDING_UNSUPPORTED = (
    "GGUF export is not supported for embedding models; use ONNX "
    "(or the sentence-transformers directory) on the serving side."
)


def write_stub_onnx(path: Path, note: str = "llm-trainer stub onnx") -> Path:
    """Write a tiny marker, not a loadable ONNX graph. Used by CPU stub tests."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"ONNX" + note.encode("utf-8"))
    return path


def export_embedding_onnx(adapter_dir: Path, out_path: Path) -> Path:
    """Export a sentence-transformers model to ONNX. Fails closed if extras are missing."""
    try:
        from sentence_transformers import SentenceTransformer
        import torch
    except ImportError as exc:
        raise RuntimeError(
            "sentence-transformers/torch are not installed; pip install -r worker/requirements-train.txt"
        ) from exc
    model = SentenceTransformer(str(adapter_dir))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        from sentence_transformers.backend import export_optimized_onnx_model

        export_optimized_onnx_model(model, "O2", str(out_path.parent))
        if out_path.exists() or (out_path.parent / "model.onnx").exists():
            return out_path if out_path.exists() else out_path.parent / "model.onnx"
    except Exception:  # noqa: BLE001 — fall through to torch.onnx
        pass
    dummy = model.tokenize(["ping"])
    ids = dummy["input_ids"]
    mask = dummy.get("attention_mask")
    if not hasattr(ids, "to"):
        ids = torch.tensor(ids)
        mask = torch.tensor(mask) if mask is not None else None
    args = (ids, mask) if mask is not None else (ids,)
    torch.onnx.export(
        model[0].auto_model,
        args,
        str(out_path),
        input_names=["input_ids", "attention_mask"][: len(args)],
        output_names=["last_hidden_state"],
        dynamic_axes={"input_ids": {0: "batch", 1: "seq"}, "attention_mask": {0: "batch", 1: "seq"}},
        opset_version=17,
    )
    return out_path
