"""Call a locally hosted model that provides a chat-completions HTTP endpoint."""

import json
import os
from urllib.request import Request, urlopen


def _call(messages, max_tokens):
    payload = {
        "model": os.environ["CATCH_MODEL"],
        "messages": messages,
        "temperature": 0,
        "max_tokens": max_tokens,
        "seed": 42,
    }
    url = os.environ.get("CATCH_ENDPOINT", "http://127.0.0.1:8080/v1/chat/completions")
    request = Request(
        url,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urlopen(request, timeout=180) as response:
        return json.load(response)["choices"][0]["message"]["content"]


def answer(messages):
    return _call(messages, 256)


def compress(messages):
    return _call(messages, 1024)
