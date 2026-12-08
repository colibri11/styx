"""Hermes 1.0 multiplex regression tests using real profile/secret scopes."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from threading import Barrier

import pytest
from agent.secret_scope import (
    UnscopedSecretError,
    reset_multiplex_context,
    reset_secret_scope,
    set_multiplex_context,
    set_secret_scope,
)
from hermes_constants import reset_hermes_home_override, set_hermes_home_override

from styx_hermes import _agent_session
from styx_hermes.client import StyxCoreClient
from styx_hermes.engine.pre_llm_hook import on_pre_llm_call
from styx_hermes.engine.post_llm_hook import on_post_llm_call
from styx_hermes.engine.transport import StyxCodexTransport
from styx_hermes.providers.memory import StyxMemoryProvider


@contextmanager
def profile(home, secrets=None):
    multiplex = set_multiplex_context(True)
    home_token = set_hermes_home_override(str(home))
    secret_token = set_secret_scope(secrets or {}, profile_home=str(home))
    try:
        yield
    finally:
        reset_secret_scope(secret_token)
        reset_hermes_home_override(home_token)
        reset_multiplex_context(multiplex)


class Client:
    base_url = "http://fake"

    def __init__(self, name):
        self.name = name
        self.calls = []
        self.closed = False

    def initialize_agent(self, agent_id, **kwargs):
        return {"agent_id": agent_id, "tools": []}

    def cognition_preturn(self, agent_id, **kwargs):
        self.calls.append(("preturn", agent_id, kwargs))
        return {"snapshot_token": self.name, "context": self.name}

    def cognition_commit(self, agent_id, **kwargs):
        kwargs["agent_id"] = agent_id
        self.calls.append(("commit", kwargs["agent_id"], kwargs))
        return {"committed": True}

    def shutdown_agent(self, agent_id):
        self.calls.append(("shutdown", agent_id, {}))

    def close(self):
        self.closed = True


def test_parallel_profiles_keep_hooks_snapshots_and_cache_scope_isolated(tmp_path):
    barrier = Barrier(2)

    def turn(name):
        with profile(tmp_path / name):
            client = Client(name)
            _agent_session.set_session(name, client, session_id="same-session")
            try:
                barrier.wait(timeout=10)
                on_pre_llm_call(session_id="same-session", turn_id="same-turn",
                                user_message="question")
                barrier.wait(timeout=10)
                on_post_llm_call(session_id="same-session", turn_id="same-turn",
                                 user_message="question", assistant_response="answer")
                kwargs = StyxCodexTransport().build_kwargs(
                    "gpt-5.5", [{"role": "user", "content": "hello"}],
                    session_id="same-session",
                )
                commit = next(item[2] for item in client.calls if item[0] == "commit")
                assert commit["agent_id"] == name
                assert commit["snapshot_token"] == name
                assert commit["parent_host_key"] is None
                return kwargs["prompt_cache_key"]
            finally:
                _agent_session.clear_session()

    with ThreadPoolExecutor(max_workers=2) as pool:
        a = pool.submit(turn, "profile-a")
        b = pool.submit(turn, "profile-b")
        assert a.result(timeout=20) != b.result(timeout=20)


def test_orphan_profile_and_unscoped_multiplex_never_use_another_binding(tmp_path):
    client = Client("a")
    with profile(tmp_path / "a"):
        _agent_session.set_session("a", client)
    try:
        with profile(tmp_path / "orphan"):
            assert _agent_session.get_session() is None
            assert on_pre_llm_call(user_message="hello") is None
            on_post_llm_call(turn_id="turn", assistant_response="hello")
            assert not client.calls
        token = set_multiplex_context(True)
        try:
            assert _agent_session.get_session() is None
            with pytest.raises(UnscopedSecretError):
                StyxCoreClient()
        finally:
            reset_multiplex_context(token)
    finally:
        _agent_session.clear_session(client=client, hermes_home=str(tmp_path / "a"))


def test_credentials_and_availability_follow_profile_not_process_env(tmp_path, monkeypatch):
    monkeypatch.setenv("STYX_HTTP_TOKEN", "foreign-process-token")
    monkeypatch.setenv("STYX_DAEMON_URL", "http://foreign-process")
    monkeypatch.setenv("STYX_SOCIAL_TOKEN", "foreign-social-token")
    with profile(tmp_path / "a", {"STYX_HTTP_TOKEN": "a-token",
                                  "STYX_DAEMON_URL": "http://a"}):
        client = StyxCoreClient()
        assert client.base_url == "http://a"
        assert client._session.headers["Authorization"] == "Bearer a-token"
        assert client._social_token is None
        assert StyxMemoryProvider().is_available()
        client.close()
    with profile(tmp_path / "b"):
        client = StyxCoreClient()
        assert client.base_url == "http://127.0.0.1:8788"
        assert "Authorization" not in client._session.headers
        assert client._social_token is None
        assert not StyxMemoryProvider().is_available()
        client.close()


def test_shutdown_one_session_preserves_other_sessions_and_profiles(tmp_path, monkeypatch):
    clients = iter([Client("a1"), Client("a2"), Client("b")])
    monkeypatch.setattr("styx_hermes.providers.memory.StyxCoreClient",
                        lambda **kwargs: next(clients))
    a1, a2, b = StyxMemoryProvider(), StyxMemoryProvider(), StyxMemoryProvider()
    with profile(tmp_path / "a"):
        a1.initialize("s1", agent_identity="a")
        a2.initialize("s2", agent_identity="a")
        first, second = a1._client, a2._client
    with profile(tmp_path / "b"):
        b.initialize("s1", agent_identity="b")
        bclient = b._client
        # Shutdown also works when Hermes calls it outside the owner's scope.
        a1.shutdown()
        assert _agent_session.get_session()[1] is bclient
        assert not any(call[0] == "shutdown" for call in first.calls)
    with profile(tmp_path / "a"):
        assert _agent_session.get_session("s2")[1] is second
        a2.shutdown()
        assert _agent_session.get_session() is None
        assert second.calls == [("shutdown", "a", {})]
    b.shutdown()


def test_profile_config_is_used_for_provider_client(tmp_path, monkeypatch):
    home = tmp_path / "profile"
    home.mkdir()
    (home / "styx.json").write_text('{"daemon_url":"http://profile-daemon"}')
    seen = {}
    def make_client(**kwargs):
        seen.update(kwargs)
        return Client("profile")
    monkeypatch.setattr("styx_hermes.providers.memory.StyxCoreClient", make_client)
    with profile(home):
        provider = StyxMemoryProvider()
        assert provider.is_available()
        provider.initialize("session", agent_identity="profile")
        assert seen["base_url"] == "http://profile-daemon"
        provider.shutdown()


def test_same_profile_sessions_and_session_switch_keep_exact_bindings(tmp_path, monkeypatch):
    clients = iter([Client("one"), Client("two")])
    monkeypatch.setattr("styx_hermes.providers.memory.StyxCoreClient",
                        lambda **kwargs: next(clients))
    with profile(tmp_path / "shared"):
        one, two = StyxMemoryProvider(), StyxMemoryProvider()
        one.initialize("session-one", agent_identity="shared")
        two.initialize("session-two", agent_identity="shared")
        try:
            assert _agent_session.get_session("session-one")[1] is one._client
            assert _agent_session.get_session("session-two")[1] is two._client
            # Child agents that skipped provider initialization remain inert.
            assert _agent_session.get_session("unbound-child") is None
            assert on_pre_llm_call(session_id="unbound-child", turn_id="t") is None
            on_post_llm_call(session_id="unbound-child", turn_id="t")
            assert not one._client.calls and not two._client.calls

            on_pre_llm_call(session_id="session-one", turn_id="same", user_message="q")
            on_pre_llm_call(session_id="session-two", turn_id="same", user_message="q")
            on_post_llm_call(session_id="session-two", turn_id="same",
                             user_message="q", assistant_response="a")
            on_post_llm_call(session_id="session-one", turn_id="same",
                             user_message="q", assistant_response="a")
            for provider, snapshot in [(one, "one"), (two, "two")]:
                commit = next(c[2] for c in provider._client.calls if c[0] == "commit")
                assert commit["snapshot_token"] == snapshot
                assert commit["parent_host_key"] is None
            one.on_session_switch("resumed-session")
            assert _agent_session.get_session("session-one") is None
            assert _agent_session.get_session("resumed-session")[1] is one._client
            assert _agent_session.get_session("session-two")[1] is two._client
        finally:
            one.shutdown()
            two.shutdown()
