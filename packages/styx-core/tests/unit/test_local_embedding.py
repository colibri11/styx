import hashlib
import math
import os
from types import SimpleNamespace

import pytest

from styx import local_embedding as local
from styx.config import StyxConfig, load
from styx.embedding import EmbeddingError, make_embedding_client
from styx.embedding_profiles import EmbeddingMigrationError, embedding_profile
from styx.http.routes import healthz


def test_clean_defaults_and_old_endpoint(monkeypatch, tmp_path):
    for key in list(os.environ):
        if key.startswith("STYX_"):
            monkeypatch.delenv(key)
    monkeypatch.setenv("STYX_DATABASE_URL", "postgresql:///fixture")
    cfg = load(tmp_path)
    assert (cfg.embedding_backend, cfg.embedding_model, cfg.embedding_dim, cfg.llm_backend) == (
        "local", local.DEFAULT_MODEL, 768, "host",
    )
    monkeypatch.setenv("STYX_OLLAMA_URL", "http://legacy.invalid")
    old = load(tmp_path)
    assert old.embedding_backend == old.llm_backend == "ollama"
    monkeypatch.setenv("STYX_EMBEDDING_BACKEND", "local")
    monkeypatch.setenv("STYX_EMBEDDING_DIM", "512")
    with pytest.raises(ValueError, match="768"):
        load(tmp_path)


def test_local_health_and_vectors_without_http(monkeypatch):
    cfg = StyxConfig(database_url="postgresql:///fixture")
    monkeypatch.setattr(healthz, "_ping_ollama", lambda *_: pytest.fail("unexpected Ollama"))
    monkeypatch.setattr(local, "_load", lambda *_: SimpleNamespace(embed=lambda *a, **kw: [3, 4]+[0]*766))
    local.check_local.cache_clear()
    try:
        assert healthz.inference_status(cfg) == ("unused", "ok", "down", 0)
        broker = SimpleNamespace(available_agents=lambda: ["one"])
        assert healthz.inference_status(cfg, broker) == ("unused", "ok", "ok", 1)
        client = make_embedding_client(**embedding_profile(cfg).client_options())
        assert client.embed("sample") == [0.6, 0.8]+[0]*766
        with pytest.raises(EmbeddingError):
            client.embed("")
    finally:
        local.check_local.cache_clear()


@pytest.mark.parametrize("values", [[0]*768, [1]*767, [math.nan]*768, [math.inf]*768])
def test_invalid_vectors(monkeypatch, values):
    monkeypatch.setattr(local, "_load", lambda *_: SimpleNamespace(embed=lambda *a, **kw: values))
    with pytest.raises(EmbeddingError):
        local.LocalEmbeddingClient(local.DEFAULT_MODEL, 768, 1, local.DEFAULT_SHA256).embed("sample")


def test_install_rejects_other_weights(tmp_path, monkeypatch):
    monkeypatch.setenv("STYX_MODEL_DIR", str(tmp_path))
    source = tmp_path / "bad.gguf"
    source.write_bytes(b"GGUF not the pinned model")
    with pytest.raises(ValueError, match="checksum"):
        local.install_default(str(source))
    assert not local.model_path(local.DEFAULT_MODEL).exists()


def test_custom_model_identity_depends_on_bytes(tmp_path):
    path = tmp_path / "example.gguf"
    cfg = StyxConfig(database_url="postgresql:///fixture", embedding_model=str(path),
                     embedding_profiles={"other": {"backend": "local", "model": str(path)}})
    with pytest.raises(EmbeddingMigrationError):
        embedding_profile(cfg)
    path.write_bytes(b"GGUF sample")
    before = embedding_profile(cfg)
    assert before.digest == hashlib.sha256(path.read_bytes()).hexdigest()
    assert before.fingerprint == embedding_profile(cfg, "other").fingerprint
    path.write_bytes(b"GGUF replacement")
    assert before.fingerprint != embedding_profile(cfg).fingerprint


@pytest.mark.skipif(os.getenv("STYX_TEST_LOCAL_GGUF") != "1", reason="requires installed GGUF")
def test_real_model_and_long_input(monkeypatch):
    monkeypatch.setattr(local.urllib.request, "urlopen", lambda *_a, **_kw: pytest.fail("network"))
    client = make_embedding_client(**embedding_profile(StyxConfig(database_url="")).client_options())
    v = client.embed("направление " * 2800)
    assert len(v) == 768 and math.hypot(*v) == pytest.approx(1)
    engine = local._load(client._path, client._digest)
    tokens = engine.tokenize(("направление " * 2800).encode())
    assert len(tokens) == 2048 and tokens[-1] == engine.token_eos()
    assert client.embed("Доставка разрешена") == pytest.approx(client.embed("Доставка разрешена"), abs=1e-5)
