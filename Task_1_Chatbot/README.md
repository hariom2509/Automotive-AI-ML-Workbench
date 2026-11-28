# Task 1 — Local LLM Chatbot

A privacy-preserving local chatbot built with **Streamlit** and **Ollama** (`mistral:latest`), running on local GPU hardware (RTX 4060 8GB).

## Features

- **100% Local Inference:** Communicates directly with `http://localhost:11434` via Ollama's `/api/chat` and `/api/tags` endpoints.
- **Streaming Responses:** Real-time token streaming via NDJSON parsing.
- **Configurable Controls:** Sidebar model selector, temperature slider (`0.0–1.0`), max tokens slider (`64–2048`), connection health indicator, and conversation reset.
- **Task 3 Integration:** Automatically intercepts part-ID queries (e.g. `A12`) using `PartsSimilarityTool` for deterministic top-5 semantic part retrieval.

## Run Locally

```bash
# Ensure Ollama is running with mistral:latest pulled
streamlit run Task_1_Chatbot/app.py
```

## Tests

```bash
pytest Task_1_Chatbot/tests/
```
