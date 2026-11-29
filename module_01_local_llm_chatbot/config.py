"""Configuration constants for the Task 1 local Ollama chatbot."""

OLLAMA_BASE_URL = "http://localhost:11434"
DEFAULT_MODEL = "mistral:latest"
DEFAULT_TEMP = 0.7
DEFAULT_MAX_TOKENS = 512
REQUEST_TIMEOUT = 60  # seconds
SYSTEM_PROMPT = "You are a helpful assistant running locally on the user's machine."

