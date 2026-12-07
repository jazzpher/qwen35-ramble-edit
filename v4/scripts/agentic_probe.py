"""Does the checkpoint work as an agent? Three things an agent loop needs, tested directly.

1. Emit a well-formed tool call when one is needed, and stop there.
2. Use the tool result, answer, and stop.
3. Do not continue after the answer.

The failure the repo documents is a termination failure, and an agent loop is exactly where a
termination failure is fatal: step 1 that never returns is a hung agent, not a wrong answer.

usage: python agentic_probe.py [port] [n_prompts] [cap]
writes: results/agentic_probe.json
"""
import json, os, re, sys, time, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "..", "results")
PORT = sys.argv[1] if len(sys.argv) > 1 else "8080"
N = int(sys.argv[2]) if len(sys.argv) > 2 else 3
CAP = int(sys.argv[3]) if len(sys.argv) > 3 else 2048

TOOLS = [{
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Current weather for a city.",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}},
                       "required": ["city"]},
    },
}, {
    "type": "function",
    "function": {
        "name": "add",
        "description": "Add two integers.",
        "parameters": {"type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
                       "required": ["a", "b"]},
    },
}]

PROMPTS = [
    "What is the weather in Manila right now? Use the tool, then tell me in one sentence.",
    "Use the add tool to compute 847 + 1295, then state the result.",
    "Find the weather in Tokyo and in Manila, then say which is warmer.",
    "Use the add tool, one call at a time, to compute 12 + 30 + 47 + 5. Then state the total.",
]


def post(body):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions",
                                 json.dumps(body).encode(), {"Content-Type": "application/json"})
    t = time.time()
    r = json.load(urllib.request.urlopen(req, timeout=3600))
    m = r["choices"][0]["message"]
    return {"reasoning": m.get("reasoning_content") or "", "content": m.get("content") or "",
            "tool_calls": m.get("tool_calls") or [], "finish": r["choices"][0]["finish_reason"],
            "tokens": r["usage"]["completion_tokens"], "sec": round(time.time() - t, 1)}


def tool_result(tc):
    """Deterministic, correct results, so a wrong final answer is the model's fault."""
    args = json.loads(tc["function"]["arguments"] or "{}")
    if tc["function"]["name"] == "get_weather":
        return {"Manila": "31 C, humid", "Tokyo": "18 C, clear"}.get(args.get("city", ""),
                                                                    "20 C, unknown city")
    return str(int(args.get("a", 0)) + int(args.get("b", 0)))


def main():
    out = {"port": PORT, "cap": CAP, "runs": []}
    for think in (False, True):
        for i, q in enumerate(PROMPTS[:N]):
            msgs = [{"role": "user", "content": q}]
            body = {"tools": TOOLS, "max_tokens": CAP, "temperature": 0.6, "top_p": 0.95,
                    "top_k": 20, "presence_penalty": 1.5, "seed": 0,
                    "chat_template_kwargs": {"enable_thinking": think}}
            turns, total = [], 0
            for step in range(5):
                try:
                    r = post({**body, "messages": msgs})
                except Exception as e:
                    turns.append({"error": str(e)})
                    break
                total += r["tokens"]
                turns.append(r)
                if not r["tool_calls"]:
                    break
                msgs = msgs + [{"role": "assistant", "content": r["content"] or None,
                                "tool_calls": r["tool_calls"]}] + \
                       [{"role": "tool", "content": tool_result(tc)} for tc in r["tool_calls"]]
            final = turns[-1].get("content") or ""
            out["runs"].append({"think": think, "prompt": i, "turns": turns, "total_tokens": total,
                                "n_turns": len(turns), "final": final,
                                "all_stopped": all(t.get("finish") in ("stop", "tool_calls")
                                                   for t in turns)})
            print(f"think={think} p{i}: {len(turns)} turns, {total} tok, "
                  f"final={final[:90]!r}", flush=True)
    json.dump(out, open(os.path.join(RESULTS, "agentic_probe.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
