import httpx
import pytest

from styx.config import load
from styx.embedding import EmbeddingError, make_embedding_client
from styx.llm import OllamaTerminalError, make_chat_client


def test_openai_generation_and_embeddings_use_independent_endpoints(monkeypatch):
    values = {
        "STYX_DATABASE_URL": "postgresql:///test",
        "STYX_LLM_BACKEND": "openai",
        "STYX_LLM_URL": "http://generation.test/v1/",
        "STYX_LLM_MODEL": "generation-model",
        "STYX_LLM_API_KEY": "chat-test",
        "STYX_EMBEDDING_BACKEND": "openai",
        "STYX_EMBEDDING_URL": "http://vectors.test/v1",
        "STYX_EMBEDDING_MODEL": "embedding-model",
        "STYX_EMBEDDING_API_KEY": "vector-test",
        "STYX_EMBEDDING_DIM": "2",
    }
    for name, value in values.items():
        monkeypatch.setenv(name, value)

    def post(url, **kwargs):
        if url.endswith("/chat/completions"):
            assert url == "http://generation.test/v1/chat/completions"
            assert kwargs["headers"]["Authorization"] == "Bearer chat-test"
            assert b'"type": "json_schema"' in kwargs["content"]
            assert b'"model": "generation-model"' in kwargs["content"]
            return httpx.Response(200, json={"choices": [{"message": {"content": '{"ok": true}'}}]})
        assert url == "http://vectors.test/v1/embeddings"
        assert kwargs["headers"]["Authorization"] == "Bearer vector-test"
        assert kwargs["json"] == {"model": "embedding-model", "input": "fixture", "encoding_format": "float"}
        return httpx.Response(200, json={"data": [{"embedding": [0, 1]}]})

    monkeypatch.setattr(httpx, "post", post)
    config = load()
    assert "chat-test" not in repr(config)
    assert "vector-test" not in repr(config)
    assert make_chat_client(config).chat_json(
        [{"role": "user", "content": "fixture"}], json_schema={"type": "object"},
    ) == {"ok": True}
    embedder = make_embedding_client(
        backend=config.embedding_backend, base_url=config.embedding_url,
        model=config.embedding_model, dim=config.embedding_dim, api_key=config.embedding_api_key,
    )
    assert embedder.embed("fixture") == [0.0, 1.0]


def test_openai_embedding_rejects_wrong_dimension(monkeypatch):
    monkeypatch.setattr(httpx, "post", lambda *a, **k: httpx.Response(
        200, json={"data": [{"embedding": [1]}]},
    ))
    embedder = make_embedding_client(backend="openai", base_url="http://test/v1", model="embed", dim=2)
    with pytest.raises(EmbeddingError, match="2 coordinates"):
        embedder.embed("fixture")


def test_openai_generation_does_not_accept_truncated_result(monkeypatch):
    from styx.config import StyxConfig

    monkeypatch.setattr(httpx, "post", lambda *a, **k: httpx.Response(200, json={
        "choices": [{"finish_reason": "length", "message": {"content": '{"ok": true}'}}],
    }))
    client = make_chat_client(StyxConfig(database_url="postgresql:///test", llm_backend="openai"))
    with pytest.raises(OllamaTerminalError, match="did not finish"):
        client.chat_json([{"role": "user", "content": "fixture"}])
