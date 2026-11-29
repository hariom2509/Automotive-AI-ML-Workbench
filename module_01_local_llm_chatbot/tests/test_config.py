"""Tests for Task 1 configuration constants."""

from module_01_local_llm_chatbot import config


def test_default_config_values():
    assert config.OLLAMA_BASE_URL.startswith("http://localhost:")
    assert config.DEFAULT_MODEL == "mistral:latest"
    assert 0.0 <= config.DEFAULT_TEMP <= 1.0
    assert config.DEFAULT_MAX_TOKENS > 0
    assert config.REQUEST_TIMEOUT > 0
    assert isinstance(config.SYSTEM_PROMPT, str) and len(config.SYSTEM_PROMPT) > 0

