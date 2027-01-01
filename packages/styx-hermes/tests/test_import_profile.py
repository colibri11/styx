import pytest
from styx_hermes import import_profile
from styx_hermes.client import StyxCoreClient


def test_profile_is_local_by_default_and_preserves_every_source(tmp_path, monkeypatch, capsys):
    home = tmp_path / "home"
    memory = home / "memories"
    memory.mkdir(parents=True)
    for path in (
        home / "SOUL.md",
        memory / "MEMORY.md",
        memory / "USER.md",
        home / "config.yaml",
        home / "USER.md",
    ):
        path.write_text(f"private {path.name} token=hidden", encoding="utf8")
    before = {p: p.read_bytes() for p in home.rglob("*") if p.is_file()}
    submitted = []

    class Client:
        def __init__(self, **kwargs):
            submitted.append(kwargs["base_url"])

        def initialize_agent(self, agent):
            submitted.append(agent)

        def import_profile(self, agent, files):
            submitted.append(files)
            return dict.fromkeys(files, "imported")

        def close(self):
            pass

    monkeypatch.setattr(import_profile, "StyxCoreClient", Client)
    args = ["--hermes-home", str(home), "--agent-id", "one", "--daemon-url", "http://127.0.0.1:8788"]
    assert import_profile.main(args) == 0 and submitted == []
    assert import_profile.main([*args, "--apply"]) == 0
    assert submitted[:2] == ["http://127.0.0.1:8788", "one"]
    assert set(submitted[2]) == {"SOUL.md", "MEMORY.md", "USER.md"}
    assert "hidden" not in str(submitted)
    output = capsys.readouterr()
    assert "private" not in output.out and "hidden" not in output.out
    assert before == {p: p.read_bytes() for p in home.rglob("*") if p.is_file()}


def test_import_rejects_symlink_and_insecure_destination(tmp_path):
    (tmp_path / "sensitive").write_text("private")
    (tmp_path / "SOUL.md").symlink_to(tmp_path / "sensitive")
    with pytest.raises(ValueError):
        import_profile.read_profile(tmp_path)
    with pytest.raises(SystemExit):
        import_profile.main(
            ["--hermes-home", str(tmp_path), "--agent-id", "test", "--daemon-url", "http://remote.invalid"]
        )


def test_world_requests_use_only_daemon_auth_and_do_not_follow_redirects(monkeypatch):
    client = StyxCoreClient(base_url="https://example.invalid", token="daemon", social_token="social")
    calls = []

    class Success:
        status_code = 200

        def json(self):
            return {"context": "result", "files": {"USER.md": "imported"}}

    def post(url, **kwargs):
        calls.append((url, kwargs))
        return Success()

    monkeypatch.setattr(client._session, "post", post)
    assert client.world_context("one", "text", "session") == "result"
    assert client.import_profile("one", {"USER.md": "text"}) == {"USER.md": "imported"}
    assert client._session.headers["Authorization"] == "Bearer daemon"
    assert calls[0][1]["json"]["session_id"] == "session"
    assert all(not kwargs["allow_redirects"] and not kwargs["headers"] for url, kwargs in calls)
    client.close()
