from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import dataclass
from typing import Protocol

import httpx

from app.config import settings

log = logging.getLogger("matchlens.llm")

# USD per million tokens (input, output). Approximate list prices; override by editing this table.
PRICES_USD_PER_MTOK: dict[str, tuple[float, float]] = {
    "llama-3.1-8b-instant": (0.05, 0.08),
    "llama-3.3-70b-versatile": (0.59, 0.79),
}


def cost_usd(model: str, tokens_in: int, tokens_out: int) -> float:
    p_in, p_out = PRICES_USD_PER_MTOK.get(model, (0.0, 0.0))
    return (tokens_in * p_in + tokens_out * p_out) / 1_000_000


class LLMError(Exception):
    """kind is one of: timeout, rate_limit, error, malformed."""

    def __init__(self, kind: str, message: str, latency_ms: int = 0):
        super().__init__(message)
        self.kind = kind
        self.latency_ms = latency_ms


@dataclass
class LLMResult:
    text: str
    tokens_in: int
    tokens_out: int
    latency_ms: int
    model: str


class LLMClient(Protocol):
    def complete_json(
        self, *, system: str, user: str, model: str, purpose: str, max_tokens: int = 700
    ) -> LLMResult: ...


class GroqClient:
    """OpenAI-compatible chat completions client (Groq by default). JSON mode, hard timeout."""

    def __init__(self, api_key: str, base_url: str, timeout_s: float):
        self._client = httpx.Client(
            base_url=base_url,
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=httpx.Timeout(timeout_s),
        )

    def complete_json(self, *, system: str, user: str, model: str, purpose: str, max_tokens: int = 700) -> LLMResult:
        body = {
            "model": model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "temperature": 0,
            "max_tokens": max_tokens,
            "response_format": {"type": "json_object"},
        }
        t0 = time.perf_counter()
        try:
            r = self._client.post("/chat/completions", json=body)
        except httpx.TimeoutException as e:
            raise LLMError("timeout", str(e), int((time.perf_counter() - t0) * 1000)) from e
        except httpx.HTTPError as e:
            raise LLMError("error", str(e), int((time.perf_counter() - t0) * 1000)) from e
        ms = int((time.perf_counter() - t0) * 1000)
        if r.status_code == 429:
            raise LLMError("rate_limit", "rate limited", ms)
        if r.status_code >= 400:
            raise LLMError("error", f"HTTP {r.status_code}: {r.text[:200]}", ms)
        try:
            data = r.json()
            text = data["choices"][0]["message"]["content"]
            usage = data.get("usage", {})
        except (KeyError, IndexError, ValueError) as e:
            raise LLMError("malformed", "unexpected response envelope", ms) from e
        return LLMResult(text, usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0), ms, model)


def parse_json_loose(text: str) -> dict:
    """Parse a JSON object; tolerate code fences and leading/trailing prose."""
    text = text.strip()
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, re.DOTALL)
        if not m:
            raise LLMError("malformed", "no JSON object in response") from None
        try:
            obj = json.loads(m.group(0))
        except json.JSONDecodeError as e:
            raise LLMError("malformed", f"invalid JSON: {e}") from e
    if not isinstance(obj, dict):
        raise LLMError("malformed", "JSON root is not an object")
    return obj


_client: LLMClient | None = None


def get_llm_client() -> LLMClient:
    global _client
    if _client is None:
        if settings.llm_provider == "groq" and settings.llm_api_key:
            _client = GroqClient(settings.llm_api_key, settings.llm_base_url, settings.llm_timeout_s)
        else:
            from app.llm.fake import FakeLLMClient

            if settings.llm_provider == "groq":
                log.warning("LLM_API_KEY not set; using FakeLLMClient (offline deterministic mode)")
            _client = FakeLLMClient()
    return _client


def set_llm_client(client: LLMClient | None) -> None:
    """Test hook."""
    global _client
    _client = client
