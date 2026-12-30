"""GGUF Q8_0 export. Real conversion uses llama.cpp; smoke/stub writes a marker file."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path


GGUF_MAGIC = b"GGUF"


def write_stub_gguf(path: Path, note: str = "llm-trainer stub artifact") -> Path:
    """Write a tiny file that is not a loadable model. Used by CPU stub and tests."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(GGUF_MAGIC + b"\x00\x00\x00\x03" + note.encode("utf-8"))
    return path


def convert_to_gguf_q8_0(merged_dir: Path, out_path: Path, llama_cpp_dir: str | None = None) -> Path:
    """Convert a merged HF directory to GGUF Q8_0 via llama.cpp, if present."""
    llama_cpp_dir = llama_cpp_dir or os.environ.get("LLAMA_CPP_DIR", "")
    if not llama_cpp_dir:
        return write_stub_gguf(out_path, "no LLAMA_CPP_DIR; placeholder Q8_0")
    convert = Path(llama_cpp_dir) / "convert_hf_to_gguf.py"
    quantize = Path(llama_cpp_dir) / "llama-quantize"
    if not convert.exists():
        convert = Path(llama_cpp_dir) / "convert-hf-to-gguf.py"
    if not convert.exists():
        return write_stub_gguf(out_path, "llama.cpp convert script not found; placeholder")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    f16_path = out_path.with_suffix(".f16.gguf")
    cmd = ["python3", str(convert), str(merged_dir), "--outfile", str(f16_path), "--outtype", "f16"]
    subprocess.check_call(cmd)
    if quantize.exists():
        subprocess.check_call([str(quantize), str(f16_path), str(out_path), "Q8_0"])
        f16_path.unlink(missing_ok=True)
    else:
        shutil.move(str(f16_path), str(out_path))
    return out_path
