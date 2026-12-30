"""Small server-side OpenAI transport with bounded requests and usage accounting.

The process budget is deliberately conservative and is not a billing guarantee:
a restart resets it. Never retries a billed call automatically.
"""
from __future__ import annotations

import contextlib
import contextvars
import json
import os
import re
import threading
import time
import urllib.error
import urllib.request
from collections import deque

class ProviderError(Exception): pass
class QuotaExceeded(ProviderError): pass

_lock = threading.Lock()
_calls: deque[float] = deque()
_usage = contextvars.ContextVar("provider_usage", default=None)
# Visitor credentials are request-scoped only; never assign to os.environ,
# model messages, graph state, sessions, caches, telemetry or disk.
_request_key = contextvars.ContextVar("request_api_key", default=None)

@contextlib.contextmanager
def use_key(key: str | None):
    token = _request_key.set(key)
    try:
        yield
    finally:
        _request_key.reset(token)

def effective_key() -> str:
    scoped=_request_key.get()
    return scoped if scoped is not None else ""  # fail closed if request context is absent

def contains_credential(text: str) -> bool:
    """Basic secret-pattern detection; not a comprehensive DLP scanner."""
    key=_request_key.get()
    return bool((key and key in text) or re.search(r"\bsk-[A-Za-z0-9_-]{18,}\b",text,re.IGNORECASE))

class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        # A bearer credential may only go to the fixed OpenAI endpoint.
        return None

def open_provider(req):
    return urllib.request.build_opener(NoRedirect()).open(req,timeout=22)


def mode() -> str:
    value = os.getenv("NEXORA_MODE", "auto").strip().lower()
    if value not in {"auto", "local", "openai"}:
        raise ValueError("NEXORA_MODE must be auto, local, or openai.")
    has_key = bool(os.getenv("OPENAI_API_KEY", "").strip())
    if value == "openai" and not has_key:
        raise RuntimeError("NEXORA_MODE=openai needs OPENAI_API_KEY.")
    return "openai" if value != "local" and has_key else "local"

def model() -> str:
    return os.getenv("OPENAI_MODEL", "gpt-4o-mini")
def embedding_model() -> str:
    return os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")

def settings() -> int:
    return max(1, min(1000, int(os.getenv("MAX_PROVIDER_CALLS_24H", "80"))))

def remaining() -> int:
    now = time.monotonic()
    with _lock:
        while _calls and now - _calls[0] >= 86400:
            _calls.popleft()
        return max(0, settings() - len(_calls))

@contextlib.contextmanager
def track():
    data = {"calls": 0, "input_tokens": 0, "output_tokens": 0, "provider_ms": 0}
    token = _usage.set(data)
    try:
        yield data
    finally:
        _usage.reset(token)

def usage_snapshot() -> dict:
    return dict(_usage.get() or {})

def request(endpoint: str, payload: dict) -> dict:
    if endpoint not in {"chat/completions", "embeddings"}:
        raise ValueError("Unsupported provider endpoint.")
    key = effective_key()
    if not key:
        raise ProviderError("OpenAI API key is not configured.")
    body = json.dumps(payload, ensure_ascii=False).encode()
    if key.encode() in body:
        raise ProviderError("Credential detected in model input. Use the dedicated API key field.")
    if len(body) > 110_000:
        raise ProviderError("Input exceeds the provider request limit.")
    now = time.monotonic()
    with _lock:
        while _calls and now - _calls[0] >= 86400:
            _calls.popleft()
        if len(_calls) >= settings():
            raise QuotaExceeded("The demo's provider-call allowance is exhausted. Try again later.")
        _calls.append(now)
    usage = _usage.get()
    if usage is not None:
        usage["calls"] += 1
    start = time.monotonic()
    req = urllib.request.Request("https://api.openai.com/v1/" + endpoint, body,
        {"Content-Type": "application/json", "Authorization": "Bearer " + key})
    try:
        with open_provider(req) as resp:
            result = json.load(resp)
    except urllib.error.HTTPError as exc:
        # Do not decode or log the provider's response body, request or credentials.
        if exc.code in (401,403):raise ProviderError("OpenAI rejected the supplied credential or its permissions.") from None
        if exc.code==429:raise ProviderError("OpenAI rate limit or quota reached. Check your project limits.") from None
        raise ProviderError("The model provider did not complete the request.") from None
    except (urllib.error.URLError, TimeoutError, ValueError):
        raise ProviderError("The model provider did not complete the request. Check API configuration and quota.") from None
    finally:
        if usage is not None:
            usage["provider_ms"] += round((time.monotonic() - start) * 1000)
    if endpoint == "chat/completions" and contains_credential(json.dumps(result,ensure_ascii=False)):
        raise ProviderError("The provider response contained a possible credential and was withheld.")
    if usage is not None:
        u = result.get("usage") or {}
        usage["input_tokens"] += int(u.get("prompt_tokens", 0) or 0)
        usage["output_tokens"] += int(u.get("completion_tokens", 0) or 0)
    return result

def completion(messages: list[dict], **kwargs) -> dict:
    payload = {"model": model(), "messages": messages,
               "max_completion_tokens": 800, "temperature": 0.2, "store": False, **kwargs}
    try:
        response = request("chat/completions", payload)
        choice = response["choices"][0]
        if choice.get("finish_reason") not in {"stop", "tool_calls"}:
            raise ProviderError("The model response was incomplete.")
        message = choice["message"]
        if message.get("refusal"):
            raise ProviderError("The model declined the request.")
        return message
    except (KeyError, IndexError, TypeError) as exc:
        raise ProviderError("The provider returned an unexpected response.") from exc

def structured(messages: list[dict], name: str, schema: dict, *, max_completion_tokens: int=800) -> dict:
    m = completion(messages, max_completion_tokens=max_completion_tokens, response_format={"type": "json_schema", "json_schema": {
        "name": name, "strict": True, "schema": schema
    }})
    try:
        obj = json.loads(m["content"])
        if not isinstance(obj, dict): raise ValueError()
        return obj
    except (KeyError, TypeError, ValueError) as exc:
        raise ProviderError("The model did not produce valid structured output.") from exc

def object_schema(properties: dict) -> dict:
    return {"type": "object", "properties": properties, "required": list(properties), "additionalProperties": False}
