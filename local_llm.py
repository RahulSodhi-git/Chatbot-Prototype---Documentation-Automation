"""Structured model calls to a loopback llama.cpp server."""

import json
import os
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def local_completion(model, schema, stage, system, prompt):
    endpoint = os.getenv("CHATBOT_LLAMA_SERVER_URL") or "http://127.0.0.1:8080"
    if stage == "retrieval_evaluation":
        endpoint = os.getenv("CHATBOT_LLAMA_EVALUATOR_URL") or endpoint
    address = urlsplit(endpoint)
    if (
        address.scheme != "http" or address.hostname not in {"127.0.0.1", "::1"}
        or address.username or address.password or address.query or address.fragment
        or address.path.rstrip("/")
    ):
        raise ValueError("The llama.cpp server URL must be an HTTP loopback origin")
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ],
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": schema.__name__, "schema": schema.model_json_schema(), "strict": True},
        },
        "chat_template_kwargs": {"enable_thinking": False},
        "temperature": 0.1, "max_tokens": 768, "stream": False,
    }
    request = Request(
        endpoint.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with build_opener(ProxyHandler({}), NoRedirect()).open(request, timeout=180) as response:
        result = json.load(response)
    if result.get("model") != model:
        raise ValueError(f"The local server did not use the requested model: {model}")
    return result["choices"][0]["message"]["content"], result.get("usage", {})
