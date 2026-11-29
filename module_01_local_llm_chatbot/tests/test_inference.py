"""Unit tests for Task 1 Ollama inference client."""

import json
from unittest.mock import MagicMock, patch

import pytest
import requests

from module_01_local_llm_chatbot.inference import (
    OllamaConnectionError,
    chat_complete,
    chat_stream,
    check_connection,
    list_models,
)


def test_ollama_reachable_true_on_200():
    mock_resp = MagicMock(status_code=200)
    with patch("module_01_local_llm_chatbot.inference.requests.get", return_value=mock_resp):
        assert check_connection() is True


def test_ollama_reachable_false_on_connection_error():
    with patch(
        "module_01_local_llm_chatbot.inference.requests.get",
        side_effect=requests.exceptions.ConnectionError("refused"),
    ):
        assert check_connection() is False


def test_list_models_parses_tags():
    mock_resp = MagicMock(status_code=200)
    mock_resp.json.return_value = {"models": [{"name": "mistral:latest"}, {"name": "llama3:8b"}]}
    with patch("module_01_local_llm_chatbot.inference.requests.get", return_value=mock_resp):
        assert list_models() == ["mistral:latest", "llama3:8b"]


def test_chat_stream_yields_deltas():
    lines = [
        json.dumps({"message": {"content": "Hello "}, "done": False}),
        json.dumps({"message": {"content": "world!"}, "done": True}),
    ]
    mock_resp = MagicMock()
    mock_resp.__enter__.return_value = mock_resp
    mock_resp.iter_lines.return_value = iter(lines)

    with patch("module_01_local_llm_chatbot.inference.requests.post", return_value=mock_resp):
        chunks = list(chat_stream([{"role": "user", "content": "Hi"}]))

    assert chunks == ["Hello ", "world!"]


def test_chat_stream_raises_on_connection_failure():
    with patch(
        "module_01_local_llm_chatbot.inference.requests.post",
        side_effect=requests.exceptions.ConnectionError("connection refused"),
    ):
        with pytest.raises(OllamaConnectionError):
            list(chat_stream([{"role": "user", "content": "Hi"}]))


def test_chat_complete_returns_text():
    mock_resp = MagicMock()
    mock_resp.json.return_value = {"message": {"content": "Local response"}}
    with patch("module_01_local_llm_chatbot.inference.requests.post", return_value=mock_resp):
        assert chat_complete([{"role": "user", "content": "Hi"}]) == "Local response"

