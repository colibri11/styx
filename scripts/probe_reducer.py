"""Local latency probe of the actual act reducer prompt, schema and response validator."""
import json
from time import perf_counter
from urllib.request import Request, urlopen
from uuid import UUID

from styx.workers.handlers.act_residue import (
    SYSTEM_PROMPT, _act_residue_json_schema, _project_input, _validate_response,
)


def sample(number, decision):
    act = UUID(int=number)
    raw = dict(agent_id="fixture", act_id=str(act), status="completed", input_line_version=0,
               channel_input={"history": []}, channel_output={"assistant_response": decision})
    projected, coordinates = _project_input(raw, agent_id="fixture", act_id=act)
    content = json.dumps(projected, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    payload = dict(model="tinyllama:latest", stream=False, format=_act_residue_json_schema(coordinates),
                   messages=[dict(role="system", content=SYSTEM_PROMPT),
                             dict(role="user", content="finalized_act_evidence:\n" + content)],
                   options=dict(temperature=0, seed=43, num_ctx=4096, num_predict=160))
    start = perf_counter()
    with urlopen(Request("http://127.0.0.1:11434/api/chat", data=json.dumps(payload).encode(),
                         headers={"Content-Type": "application/json"}), timeout=180) as response:
        result = json.load(response)
    try:
        empty, _, _ = _validate_response(json.loads(result["message"]["content"]), coordinates)
        outcome = "no_residue" if empty else "validated"
    except ValueError:
        outcome = "invalid"
    elapsed = (perf_counter() - start) * 1000
    return dict(case=number, outcome=outcome, ms=round(elapsed), over_350=elapsed > 350,
                prompt_tokens=result["prompt_eval_count"], stop=result["done_reason"])


if __name__ == "__main__":
    for index, decision in enumerate(["HOLD shipment", "RELEASE shipment", "OK"] * 2, 1):
        print(json.dumps(sample(index, decision)), flush=True)
