"""Ollama HTTP API client for local LLM inference."""

import json
from collections.abc import Generator
from typing import Any

import requests

from module_01_local_llm_chatbot.config import (
    DEFAULT_MAX_TOKENS,
    DEFAULT_MODEL,
    DEFAULT_TEMP,
    OLLAMA_BASE_URL,
    REQUEST_TIMEOUT,
)


class OllamaConnectionError(Exception):
    """Raised when the local Ollama server is unreachable or returns an error."""


def check_connection(base_url: str = OLLAMA_BASE_URL, timeout: int = 5) -> bool:
    """Return True if the Ollama server responds with HTTP 200 on /api/tags."""
    try:
        resp = requests.get(f"{base_url.rstrip('/')}/api/tags", timeout=timeout)
        return resp.status_code == 200
    except requests.exceptions.RequestException:
        return False


def list_models(base_url: str = OLLAMA_BASE_URL, timeout: int = 5) -> list[str]:
    """Return the list of locally available model names from Ollama."""
    try:
        resp = requests.get(f"{base_url.rstrip('/')}/api/tags", timeout=timeout)
        resp.raise_for_status()
        data = resp.json()
        return [m["name"] for m in data.get("models", []) if "name" in m]
    except (requests.exceptions.RequestException, ValueError) as exc:
        raise OllamaConnectionError(
            f"Unable to list models from Ollama at {base_url}: {exc}"
        ) from exc


def _build_payload(
    messages: list[dict[str, str]],
    model: str,
    temperature: float,
    max_tokens: int,
    stream: bool,
) -> dict[str, Any]:
    return {
        "model": model,
        "messages": messages,
        "stream": stream,
        "options": {
            "temperature": temperature,
            "num_predict": max_tokens,
        },
    }


def chat_stream(
    messages: list[dict[str, str]],
    model: str = DEFAULT_MODEL,
    temperature: float = DEFAULT_TEMP,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    base_url: str = OLLAMA_BASE_URL,
    timeout: int = REQUEST_TIMEOUT,
) -> Generator[str, None, None]:
    """Stream assistant response chunks from Ollama /api/chat."""
    url = f"{base_url.rstrip('/')}/api/chat"
    payload = _build_payload(messages, model, temperature, max_tokens, stream=True)

    try:
        with requests.post(url, json=payload, stream=True, timeout=timeout) as resp:
            resp.raise_for_status()
            for raw_line in resp.iter_lines(decode_unicode=True):
                if not raw_line:
                    continue
                chunk = json.loads(raw_line)
                content = chunk.get("message", {}).get("content", "")
                if content:
                    yield content
                if chunk.get("done", False):
                    break
    except (requests.exceptions.RequestException, json.JSONDecodeError) as exc:
        raise OllamaConnectionError(
            f"Streaming inference failed against Ollama at {base_url}: {exc}"
        ) from exc


def chat_complete(
    messages: list[dict[str, str]],
    model: str = DEFAULT_MODEL,
    temperature: float = DEFAULT_TEMP,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    base_url: str = OLLAMA_BASE_URL,
    timeout: int = REQUEST_TIMEOUT,
) -> str:
    """Return the full assistant response (non-streaming fallback)."""
    url = f"{base_url.rstrip('/')}/api/chat"
    payload = _build_payload(messages, model, temperature, max_tokens, stream=False)

    try:
        resp = requests.post(url, json=payload, timeout=timeout)
        resp.raise_for_status()
        data = resp.json()
        return data.get("message", {}).get("content", "")
    except (requests.exceptions.RequestException, ValueError) as exc:
        raise OllamaConnectionError(
            f"Completion inference failed against Ollama at {base_url}: {exc}"
        ) from exc

