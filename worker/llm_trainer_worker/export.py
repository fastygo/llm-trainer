"""GGUF Q8_0 export. Real conversion uses llama.cpp; smoke/stub writes a marker file."""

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
