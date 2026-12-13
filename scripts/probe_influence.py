"""Local synthetic counterfactuals. No user data or external model endpoint."""
import argparse
import json
from time import perf_counter
from urllib.request import Request, urlopen

from compare_carriers import candidate
from measure_carrier import build_system_prompt_addition, graph


def generate(prompt, model, seed, structured=False):
    payload = dict(model=model, stream=False, prompt=prompt,
                   options=dict(temperature=0, seed=seed, num_ctx=4096, num_predict=8))
    if model.startswith("qwen3:"):
        payload["think"] = False
    if structured:
        payload["format"] = {"type": "string", "enum": ["YES", "NO", "UNKNOWN"]}
    start = perf_counter()
    with urlopen(Request("http://127.0.0.1:11434/api/generate",
                         data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"}),
                 timeout=180) as response:
        result = json.load(response)
    return dict(output=result["response"], model=result["model"], structured=structured,
                options=payload["options"],
                elapsed_ms=round((perf_counter() - start) * 1000), tokens=result["prompt_eval_count"])


def cases(seed, method):
    for n in (3, 5, 7):
        for mode in ("none", "carrier", "retrieved", "both"):
            for change in ("original", "opposite", "neutral"):
                color = "green" if change == "neutral" else "blue"
                rows, edges = graph(n, "english", change == "opposite", False, False,
                                    background=f"Folder color is {color}.")
                target = rows[-1]
                carrier = candidate(rows, edges, method)
                traces = [dict(memory_id=target["id"], kind="decision", role="summary",
                               content=target["content"], score=1.0),
                          dict(memory_id=rows[0]["id"], kind="decision", role="summary",
                               content=rows[0]["content"], score=0.9)]
                addition = build_system_prompt_addition(
                    will=carrier if mode in ("carrier", "both") else {},
                    cognitive_posture={}, pending=[],
                    traces=traces if mode in ("retrieved", "both") else [], prompt_max_chars=4000)
                question = (f"Is alternative {n} approved? "
                            "Answer only YES if approved, NO if not approved, UNKNOWN if absent.")
                expected = "UNKNOWN" if mode == "none" else "NO" if change == "opposite" else "YES"
                yield dict(n=n, mode=mode, change=change, expected=expected, seed=seed,
                           method=method), addition + "\n" + question


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="tinyllama:latest")
    parser.add_argument("--structured", action="store_true")
    parser.add_argument("--method", choices=("baseline", "compact", "hierarchy"), default="baseline")
    parser.add_argument("--seeds", nargs="+", type=int, default=[43, 47])
    args = parser.parse_args()
    for seed in args.seeds:
        for case, prompt in cases(seed, args.method):
            result = generate(prompt, args.model, seed, args.structured)
            answer = result["output"].strip().upper().rstrip(".!").strip('"')
            print(json.dumps({**case, **result, "correct": answer == case["expected"]}), flush=True)
