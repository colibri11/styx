import json
from types import SimpleNamespace

from styx_hermes.host_model import _execute


def test_hermes_host_model_uses_structured_call_for_bound_agent():
    calls = []
    schema = {"type": "object"}

    def complete_structured(**kwargs):
        assert kwargs["purpose"] == "styx.memory"
        assert kwargs["instructions"] == "extraction instructions"
        assert kwargs["input"] == [{"type": "text", "text": "bounded evidence"}]
        assert kwargs["json_schema"] == schema
        assert "provider" not in kwargs and "model" not in kwargs
        return SimpleNamespace(parsed={"valid": True}, text="")

    def post(url, **kwargs):
        calls.append((url, kwargs["json"]))
        return SimpleNamespace(status_code=200, raise_for_status=lambda: None)

    _execute(SimpleNamespace(post=post), "http://styx.test", "styx-agent",
             SimpleNamespace(complete_structured=complete_structured), {
                 "request_id": "request", "json_schema": schema, "timeout_s": 10,
                 "messages": [
                     {"role": "system", "content": "extraction instructions"},
                     {"role": "user", "content": "bounded evidence"},
                 ],
             })
    [(url, result)] = calls
    assert url == "http://styx.test/model/host/complete"
    assert result["agent_id"] == "styx-agent"
    assert result["request_id"] == "request"
    assert result["status"] == "ok"
    assert json.loads(result["text"]) == {"valid": True}
