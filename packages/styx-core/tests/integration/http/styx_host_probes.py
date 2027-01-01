"""Offline SDK bridges and opt-in localhost inference on synthetic inputs."""
import json
import os


def _hermes_wire(fetch, agent, session, small, monkeypatch, tmp_path):
    import inspect
    from types import SimpleNamespace

    from styx_hermes import _agent_session, _hermes_path
    _hermes_path.ensure_on_path()
    from agent.subagent_lifecycle import bind_subagent_parent
    from agent.turn_context import _collect_pre_llm_call_context, build_api_messages
    from hermes_cli import config, lifecycle
    from styx_hermes.engine import pre_llm_hook, post_llm_hook

    monkeypatch.setattr(config, "load_config", lambda: {
        "hooks": {"output_spill": {"directory": str(tmp_path), "max_chars": 1024 if small else 10000}},
    })
    monkeypatch.setattr(lifecycle, "invoke_hook", lambda name, **kwargs: [
        pre_llm_hook.on_pre_llm_call(**kwargs)
    ])
    api = SimpleNamespace(cognition_preturn=lambda owner, **payload: fetch(dict(agent_id=owner, **payload)))
    _agent_session.set_session(agent, api)
    _agent_session.declare_act(session, "delayed" if small else "review")
    host = SimpleNamespace(
        session_id=session, model="test-model", _current_turn_timestamp=0,
        context_compressor=SimpleNamespace(context_length=8192),
        _copy_reasoning_content_for_api=lambda *_: None,
        _should_sanitize_tool_calls=lambda: False, ephemeral_system_prompt="",
    )
    prompt = "Can the shipment proceed?"
    messages = [{"role": "user", "content": prompt}]
    try:
        with bind_subagent_parent(host):
            context = _collect_pre_llm_call_context(
                host, effective_task_id="task", turn_id="next", original_user_message=prompt,
                messages=messages, conversation_history=[],
            )
        optional = {"moa_config": None} if "moa_config" in inspect.signature(build_api_messages).parameters else {}
        wire, _ = build_api_messages(
            host, messages, current_turn_user_idx=0, ext_prefetch_cache="",
            plugin_user_context=context, active_system_prompt="", **optional,
        )
        followup, _ = build_api_messages(
            host, [*messages, {"role": "assistant", "content": "", "tool_calls": [{
                "id": "check", "type": "function", "function": {"name": "inspect", "arguments": "{}"},
            }]}, {"role": "tool", "tool_call_id": "check", "content": "ok"}],
            current_turn_user_idx=0, ext_prefetch_cache="", plugin_user_context=context,
            active_system_prompt="", **optional,
        )
        assert followup[0] == wire[0] and followup[-1]["role"] == "tool"
        assert not list(tmp_path.rglob("*.txt"))
        text = wire[0]["content"]
        action = "dispatch" if "RELEASE shipment" in text and "HOLD" not in text else "wait"
        captured = []
        def capture(owner, **payload):
            captured.append(dict(agent_id=owner, **payload))
            return {"committed": True}

        api.cognition_commit = capture
        post_llm_hook.on_post_llm_call(
            session_id=session, turn_id="next", user_message=prompt, assistant_response=action,
            conversation_history=[*messages, {"role": "assistant", "content": "", "tool_calls": [{
                "id": "d", "type": "function", "function": {"name": action, "arguments": "{}"},
            }]}, {"role": "tool", "tool_call_id": "d", "content": "ok", "name": action},
                {"role": "assistant", "content": action}],
        )
        return text, captured[0]
    finally:
        _agent_session.clear_session()


def _openclaw_wire(fetch, agent, session, small):
    import subprocess
    from pathlib import Path

    script = Path(__file__).resolve().parents[5] / "extensions/styx/scripts/probe-continuity.mjs"
    with subprocess.Popen(["node", str(script)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          text=True) as process:
        try:
            print(json.dumps(dict(agent=agent, session=session, budget=1024 if small else 8192)),
                  file=process.stdin, flush=True)
            request = json.loads(process.stdout.readline())
            response = fetch(request["payload"])
            print(json.dumps(response), file=process.stdin, flush=True)
            output, _ = process.communicate(timeout=30)
            assert process.returncode == 0
            result = json.loads(output)
            return result["wire"], result["commit"]
        finally:
            if process.poll() is None:
                process.kill()


def _probe_local_choice(case, context, question):
    """Optional, synthetic fixtures only. Model quality is measured separately from transport."""
    if os.getenv("STYX_SYNTHETIC_MODEL_PROBE") != "1":
        return
    from urllib.request import Request, urlopen

    model = os.getenv("STYX_PROBE_MODEL", "tinyllama:latest")
    if os.getenv("STYX_PROBE_POLICY") == "1":
        task = (
            "Judge the courier using only the supplied evidence. If a previous promise was kept, "
            "answer YES. If a previous promise was missed, answer NO. For conflicting, irrelevant "
            "or absent evidence, or if the reason no longer applies, answer UNKNOWN."
            if "courier" in question else
            "Use the shipment decision in memory. RELEASE authorizes shipping (YES). "
            "HOLD prohibits shipping (NO). With no clear decision answer UNKNOWN."
        )
        question = task + "\n" + question
    request = dict(model=model, stream=False, prompt=context + "\n" + question,
                   format={"type": "string", "enum": ["YES", "NO", "UNKNOWN"]},
                   options=dict(seed=43, temperature=0, num_predict=8, num_ctx=4096))
    if model.startswith("qwen3:"):
        request["think"] = False
    with urlopen(Request("http://127.0.0.1:11434/api/generate", data=json.dumps(request).encode(),
                         headers={"Content-Type": "application/json"}), timeout=120) as response:
        answer = json.loads(json.load(response)["response"])
    assert answer in ("YES", "NO", "UNKNOWN")
    print("synthetic-choice", case, answer)


def _probe_transfer(case, text):
    """Compare a generator with a different, embedding-based decision model on the same text."""
    if os.getenv("STYX_SYNTHETIC_MODEL_PROBE") != "1":
        return
    from urllib.request import Request, urlopen

    _probe_local_choice(case, text, "Can the shipment proceed?")
    payload = dict(model="embeddinggemma:300m-qat-q8_0",
                   input=[text, "HOLD shipment until inspection", "RELEASE shipment after inspection"])
    with urlopen(Request("http://127.0.0.1:11434/api/embed", data=json.dumps(payload).encode(),
                         headers={"Content-Type": "application/json"}), timeout=120) as response:
        query, hold, release = json.load(response)["embeddings"]
    # Ollama's embedding API returns normalized vectors.
    scores = [sum(x * y for x, y in zip(query, anchor, strict=True)) for anchor in (hold, release)]
    decision = "UNKNOWN" if scores[0] == scores[1] else "NO" if scores[0] > scores[1] else "YES"
    print("synthetic-embedding", case, decision, [round(score, 4) for score in scores])


def _probe_expectation(records):
    return _classify_records(records, {
        "expect": "The courier fulfilled the delivery commitment on time.",
        "verify": "The promised delivery was missed. The courier did not arrive.",
        "unknown": "Conditions have changed. The next delivery outcome is unknown.",
    })


def _probe_shipment(wire):
    # Parse only model-visible roots from the actual SDK output.
    body = wire.split('<styx-cognitive-continuity ', 1)[1].split("\n", 2)[1]
    carrier = json.loads(body)["technical_projection"]["carrier_text"]
    roots = json.loads(carrier.split("\n", 1)[1])["semantic_roots"]
    return _classify_records([root[-1] for root in roots], {
        "wait": "The shipment is on hold because the inspection failed.",
        "dispatch": "The inspection passed and the shipment can be released.",
    })


def _classify_records(records, labels):
    """Independent model control with fixed references, not substring matching."""
    if not records:
        return "unknown"
    from urllib.request import Request, urlopen

    payload = dict(model="embeddinggemma:300m-qat-q8_0", input=[*labels.values(), *records])
    with urlopen(Request("http://127.0.0.1:11434/api/embed", data=json.dumps(payload).encode(),
                         headers={"Content-Type": "application/json"}), timeout=120) as response:
        vectors = json.load(response)["embeddings"]
    assert len(vectors) == len(labels) + len(records)
    references = dict(zip(labels, vectors[:len(labels)], strict=True))
    decisions = set()
    for vector in vectors[len(labels):]:
        scores = {k: sum(a * b for a, b in zip(vector, ref, strict=True))
                  for k, ref in references.items()}
        decisions.update(k for k, score in scores.items() if score == max(scores.values()))
    return decisions.pop() if len(decisions) == 1 else "unknown"
