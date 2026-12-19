"""A small chat client with structured output. Ollama by default, a stub for tests."""

import json
import time
from dataclasses import dataclass
from typing import Protocol

import requests


class LLMError(RuntimeError):
    """The model could not be reached, timed out, or did not return usable output."""


@dataclass
class LLMResult:
    text: str
    data: dict | None  # parsed JSON when a schema was given
    latency_ms: float
    model: str


class LLMClient(Protocol):
    model: str

    def chat(self, messages: list[dict], schema: dict | None = None, timeout: float | None = None,
             max_tokens: int = 400) -> LLMResult: ...  # fmt: skip

    def available(self) -> bool: ...


class OllamaClient:
    """Local Ollama server. temperature 0 and a JSON schema keep the output repeatable."""

    def __init__(self, model, host="http://localhost:11434", timeout=120.0, num_ctx=3072,
                 keep_alive="10m"):  # fmt: skip
        self.model, self.host, self.timeout = model, host.rstrip("/"), timeout
        self.num_ctx, self.keep_alive = num_ctx, keep_alive

    def available(self):
        try:
            r = requests.get(f"{self.host}/api/tags", timeout=2)
            names = {m["name"] for m in r.json().get("models", [])}
            return self.model in names or f"{self.model}:latest" in names
        except (requests.RequestException, ValueError):
            return False

    def chat(self, messages, schema=None, timeout=None, max_tokens=400):
        body = {"model": self.model, "messages": messages, "stream": False,
                "keep_alive": self.keep_alive,
                "options": {"temperature": 0, "num_ctx": self.num_ctx,
                            "num_predict": max_tokens, "seed": 7}}  # fmt: skip
        if schema is not None:
            body["format"] = schema
        start = time.perf_counter()
        try:
            r = requests.post(f"{self.host}/api/chat", json=body, timeout=timeout or self.timeout)
            r.raise_for_status()
            text = r.json()["message"]["content"]
        except (requests.RequestException, KeyError, ValueError) as err:
            raise LLMError(f"ollama call failed: {err}") from err
        ms = (time.perf_counter() - start) * 1000
        data = None
        if schema is not None:
            try:
                data = json.loads(text)
            except ValueError as err:
                raise LLMError(f"model returned invalid JSON: {text[:80]!r}") from err
        return LLMResult(text, data, ms, self.model)


class StubClient:
    """Scripted client for tests and CI. replies is a list or a function(messages) -> str|dict.

    A reply that is an Exception instance is raised. calls keeps every messages list.
    """

    def __init__(self, replies, model="stub"):
        self.model, self.calls = model, []
        self._replies = replies
        self._i = 0

    def available(self):
        return True

    def chat(self, messages, schema=None, timeout=None, max_tokens=400):
        self.calls.append(messages)
        reply = self._replies(messages) if callable(self._replies) else self._next()
        if isinstance(reply, Exception):
            raise reply
        text = reply if isinstance(reply, str) else json.dumps(reply)
        data = None
        if schema is not None:
            try:
                data = json.loads(text)
            except ValueError as err:
                raise LLMError("model returned invalid JSON") from err
        return LLMResult(text, data, 1.0, self.model)

    def _next(self):
        reply = self._replies[min(self._i, len(self._replies) - 1)]
        self._i += 1
        return reply
