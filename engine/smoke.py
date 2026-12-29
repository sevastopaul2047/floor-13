"""Verify readiness and structured output without using any experiment prompt."""

import json
from urllib.request import Request, urlopen

base = "http://127.0.0.1:8080"
with urlopen(base + "/health", timeout=10) as response:
    health = json.load(response)
    print(health)
    if health.get("status") != "ok":
        raise RuntimeError("Server not ready")

payload = {
    "model": "editor",
    "messages": [{"role": "user", "content": 'Return only the JSON object {"ok":true}.'}],
    "response_format": {"type": "json_object"},
    "max_tokens": 32,
    "temperature": 0,
    "seed": 42,
}
request = Request(
    base + "/v1/chat/completions",
    json.dumps(payload).encode(),
    {"Content-Type": "application/json"},
)
with urlopen(request, timeout=120) as response:
    completion = json.load(response)
    print(completion)
    content = json.loads(completion["choices"][0]["message"]["content"])
    if not isinstance(content, dict) or content.get("ok") is not True:
        raise ValueError(content)
