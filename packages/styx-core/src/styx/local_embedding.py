"""In-process GGUF encoding. Only the explicit install command accesses the network."""
from __future__ import annotations

import hashlib
import math
import os
import re
import shutil
import struct
import tempfile
import threading
import urllib.request
from functools import lru_cache
from pathlib import Path

from styx.embedding import EmbeddingError, EmbeddingUnavailable

DEFAULT_MODEL = "embeddinggemma:300m-qat-q8_0"
SOURCE_SHA256 = "ed705a9a986a4c6c26bb9cdd92e232ec1ca1525ae952e41c8600793d6e28ebb3"
DEFAULT_SHA256 = "b9fb70bd8d34749211326aaea27893dbb31e4726c2f1b1e3f50051193a655975"
MODEL_URL = f"https://registry.ollama.ai/v2/library/embeddinggemma/blobs/sha256:{SOURCE_SHA256}"
_lock = threading.Lock()


def model_path(model: str) -> Path:
    if model == DEFAULT_MODEL:
        directory = Path(os.getenv("STYX_MODEL_DIR") or "~/.cache/styx/models").expanduser()
        return directory / "embeddinggemma-300m-qat-q8_0-llama.gguf"
    path = Path(model).expanduser()
    if not path.is_absolute() or path.suffix.lower() != ".gguf":
        raise ValueError("Expected embeddinggemma:300m-qat-q8_0 or an absolute GGUF path")
    return path


@lru_cache(maxsize=32)
def _digest(path: Path, identity: tuple[int, ...]) -> str:
    with path.open("rb") as stream:
        if stream.read(4) != b"GGUF":
            raise ValueError("Expected GGUF weights")
        stream.seek(0)
        return hashlib.file_digest(stream, "sha256").hexdigest()


def model_digest(model: str) -> str:
    path = model_path(model)
    try:
        st = path.stat()
        digest = _digest(path, (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns))
    except OSError as exc:
        raise ValueError(f"Cannot read {path}. Install weights with styx embedding-model") from exc
    if model == DEFAULT_MODEL and digest != DEFAULT_SHA256:
        raise ValueError("EmbeddingGemma GGUF checksum mismatch")
    return digest


def _adapt_header(source, output) -> None:
    """Only called for SOURCE_SHA256. Re-label the Ollama GGUF, copying tensor data verbatim."""
    # These boundaries belong to this exact v3 artifact. Both files are hash-checked.
    metadata_end, directory_end = 6_511_456, 6_530_165
    raw = source.read(directory_end)
    header = raw[:16] + struct.pack("<Q", 41) + raw[24:metadata_end]  # 37 entries + four sizes
    header = header.replace(struct.pack("<Q", 6) + b"gemma3", struct.pack("<Q", 15) + b"gemma-embedding")
    header = re.sub(
        rb"(.\x00{7})gemma3\.",
        lambda match: struct.pack("<Q", match[1][0] + 9) + b"gemma-embedding.",
        header,
    )
    for layer, width, height in ((2, 768, 3072), (3, 3072, 768)):
        for axis, value in (("in", width), ("out", height)):
            key = f"gemma-embedding.dense_{layer}_feat_{axis}".encode()
            header += struct.pack("<Q", len(key)) + key + struct.pack("<II", 4, value)
    directory = raw[metadata_end:].replace(b"dense.0.weight", b"dense_2.weight")
    header += directory.replace(b"dense.1.weight", b"dense_3.weight")
    output.write(header + bytes(-len(header) % 32))
    source.seek(directory_end + (-directory_end % 32))
    shutil.copyfileobj(source, output, length=1024 * 1024)


def install_default(source: str | None) -> Path:
    target = model_path(DEFAULT_MODEL)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        model_digest(DEFAULT_MODEL)
        return target
    with tempfile.TemporaryFile(dir=target.parent) as raw, tempfile.NamedTemporaryFile(dir=target.parent) as tmp:
        with (open(source, "rb") if source else urllib.request.urlopen(MODEL_URL, timeout=120)) as stream:
            shutil.copyfileobj(stream, raw, length=1024 * 1024)
        raw.seek(0)
        if hashlib.file_digest(raw, "sha256").hexdigest() != SOURCE_SHA256:
            raise ValueError("Unexpected model checksum, installation aborted")
        raw.seek(0)
        _adapt_header(raw, tmp)
        tmp.seek(0)
        if hashlib.file_digest(tmp, "sha256").hexdigest() != DEFAULT_SHA256:
            raise ValueError("Adapted GGUF checksum mismatch")
        os.link(tmp.name, target)
    return target


@lru_cache(maxsize=4)
def _load(path: str, digest: str):
    # Caller holds _lock. llama.cpp contexts are mutable even for a single input.
    try:
        from llama_cpp import Llama, LLAMA_POOLING_TYPE_NONE
    except (ImportError, OSError) as exc:
        raise EmbeddingUnavailable("Install styx-core[local] for internal embeddings") from exc
    try:
        if model_digest(path) != digest:
            raise EmbeddingError("GGUF checksum mismatch")

        class Encoder(Llama):
            # Preserve EOS at the context boundary, as in the source runtime.
            def tokenize(self, text: bytes, add_bos: bool = True, special: bool = False) -> list[int]:
                tokens = super().tokenize(text, add_bos, special)
                if len(tokens) > 2048 and tokens[-1] == self.token_eos():
                    return tokens[:2047] + tokens[-1:]
                return tokens

        engine = Encoder(
            model_path=path, embedding=True, n_ctx=2048, n_batch=2048,
            n_ubatch=2048, n_gpu_layers=0, verbose=False,
        )
        if engine.pooling_type() == LLAMA_POOLING_TYPE_NONE or engine.n_embd() != 768:
            raise EmbeddingError("Expected a pooled 768-dimensional GGUF embedding model")
        if model_digest(path) != digest:
            raise EmbeddingError("GGUF file changed during load")
        return engine
    except EmbeddingError:
        raise
    except Exception as exc:
        raise EmbeddingUnavailable(f"Cannot initialize GGUF embedding model at {path}. Check weights and runtime") from exc


class LocalEmbeddingClient:
    dim = 768

    def __init__(self, model: str, dim: int, timeout: float, digest: str = "") -> None:
        if dim != self.dim:
            raise ValueError("Internal embeddings require 768 dimensions")
        self._path = str(model_path(model).resolve())
        self._digest = digest or model_digest(model)
        self._timeout = timeout

    def embed(self, text: str) -> list[float]:
        if not text:
            raise EmbeddingError("Empty embedding input")
        if not _lock.acquire(timeout=self._timeout):
            raise EmbeddingUnavailable("Internal embedding queue timeout")
        try:
            engine = _load(self._path, self._digest)
            vector = engine.embed(text, normalize=False, truncate=True)
            if len(vector) != self.dim:
                raise EmbeddingError("Unexpected GGUF output dimension")
            norm = math.hypot(*vector)
            if not math.isfinite(norm) or norm == 0:
                raise EmbeddingError("Invalid GGUF vector")
            return [v / norm for v in vector]
        except EmbeddingError:
            raise
        except Exception as exc:
            raise EmbeddingError("GGUF inference failed") from exc
        finally:
            _lock.release()


@lru_cache(maxsize=4)
def check_local(model: str, digest: str) -> None:
    """Probe each model once. Readiness checks must not queue inference on every poll."""
    LocalEmbeddingClient(model, 768, 30.0, digest).embed("Styx")
