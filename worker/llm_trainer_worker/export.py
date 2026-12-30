"""Model export: GGUF Q8_0 via llama.cpp convert is the primary artifact.

Generation and embedding checkpoints both convert with convert_hf_to_gguf.py
then llama-quantize Q8_0. Embeddings are served with llama.cpp embedding mode.
ONNX is optional/secondary for embeddings only.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from pathlib import Path


GGUF_MAGIC = b"GGUF"

ONNX_SECONDARY = (
    "ONNX is optional/secondary; the primary embedding artifact is GGUF Q8_0 "
    "via llama.cpp convert (served with llama.cpp embedding mode)."
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_stub_gguf(path: Path, note: str = "llm-trainer stub artifact") -> Path:
    """Write a tiny file that is not a loadable model. Used by CPU stub and tests."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(GGUF_MAGIC + b"\x00\x00\x00\x03" + note.encode("utf-8"))
    return path


def find_llama_bin(llama_cpp_dir: str, name: str) -> Path | None:
    root = Path(llama_cpp_dir)
    for cand in (
        root / name,
        root / "build" / "bin" / name,
        root / "bin" / name,
    ):
        if cand.exists():
            return cand
    return None


def find_llama_quantize(llama_cpp_dir: str) -> Path | None:
    return find_llama_bin(llama_cpp_dir, "llama-quantize")


def find_llama_embedding(llama_cpp_dir: str) -> Path | None:
    for name in ("llama-embedding", "llama-cli"):
        found = find_llama_bin(llama_cpp_dir, name)
        if found is not None:
            return found
    return None


def convert_script(llama_cpp_dir: str) -> Path | None:
    root = Path(llama_cpp_dir)
    for name in ("convert_hf_to_gguf.py", "convert-hf-to-gguf.py"):
        p = root / name
        if p.exists():
            return p
    return None


def llama_cpp_unavailable_reason(llama_cpp_dir: str | None = None) -> str | None:
    """Return an explicit skip/fail reason, or None if convert + quantize are present."""
    llama_cpp_dir = llama_cpp_dir or os.environ.get("LLAMA_CPP_DIR", "")
    if not llama_cpp_dir:
        return "llama.cpp is unavailable (LLAMA_CPP_DIR unset); install with scripts/install-llama-cpp.sh"
    if convert_script(llama_cpp_dir) is None:
        return f"llama.cpp is unavailable (convert script missing under {llama_cpp_dir})"
    if find_llama_quantize(llama_cpp_dir) is None:
        return f"llama.cpp is unavailable (llama-quantize missing under {llama_cpp_dir})"
    return None


def huggingface_dir_for_gguf(path: Path) -> Path:
    """llama.cpp convert wants a Hugging Face checkpoint, not a SentenceTransformer wrapper."""
    path = Path(path)
    modules = path / "modules.json"
    if modules.exists():
        try:
            data = json.loads(modules.read_text(encoding="utf-8"))
            if isinstance(data, list):
                for item in data:
                    sub = path / str((item or {}).get("path") or "")
                    if (sub / "config.json").exists():
                        return sub
        except (OSError, json.JSONDecodeError, TypeError):
            pass
    for cand in (path, path / "0_Transformer", path / "0_BERT"):
        if (cand / "config.json").exists():
            return cand
    return path


def convert_to_gguf_q8_0(merged_dir: Path, out_path: Path, llama_cpp_dir: str | None = None) -> Path:
    """Convert a merged HF directory to GGUF Q8_0. Fails closed if llama-quantize is missing."""
    llama_cpp_dir = llama_cpp_dir or os.environ.get("LLAMA_CPP_DIR", "")
    why = llama_cpp_unavailable_reason(llama_cpp_dir)
    if why:
        raise RuntimeError(why + "; refusing to label F16 or a marker as Q8_0")
    convert = convert_script(llama_cpp_dir)
    quantize = find_llama_quantize(llama_cpp_dir)
    assert convert is not None and quantize is not None
    merged_dir = huggingface_dir_for_gguf(Path(merged_dir))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    f16_path = out_path.with_suffix(".f16.gguf")
    cmd = ["python3", str(convert), str(merged_dir), "--outfile", str(f16_path), "--outtype", "f16"]
    subprocess.check_call(cmd)
    subprocess.check_call([str(quantize), str(f16_path), str(out_path), "Q8_0"])
    f16_path.unlink(missing_ok=True)
    return out_path


def write_stub_onnx(path: Path, note: str = "llm-trainer stub onnx") -> Path:
    """Write a tiny marker, not a loadable ONNX graph. Used by CPU stub tests."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"ONNX" + note.encode("utf-8"))
    return path


def export_embedding_onnx(adapter_dir: Path, out_path: Path) -> Path:
    """Optional/secondary ONNX export. Primary serving artifact is GGUF Q8_0."""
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
