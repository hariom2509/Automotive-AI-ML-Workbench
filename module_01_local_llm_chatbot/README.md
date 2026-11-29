# Module 01 — Automotive Parts Intelligence Assistant (Task 1)

A privacy-preserving local chatbot built with **Streamlit** and **Ollama** (`mistral:latest`).

## Features

- **100% Local Inference:** Communicates directly with `http://localhost:11434` via Ollama's `/api/chat` and `/api/tags` endpoints.
- **Streaming Responses:** Real-time token streaming via NDJSON parsing.
- **Configurable Controls:** Sidebar model selector, temperature slider (`0.0–1.0`), max tokens slider (`64–2048`), connection health indicator, and conversation reset.
- **Module 03 Integration & Graceful Degradation:** Intercepts similarity/alternative requests and bare part IDs (e.g. `A12`) via `PartsSimilarityTool` for deterministic top-5 retrieval; logs and surfaces a `st.warning` if the similarity service cannot initialize without breaking normal chat.

## Run Locally

```bash
# Start Ollama desktop app (or `ollama serve` in another terminal) and pull mistral:latest
ollama pull mistral:latest
streamlit run module_01_local_llm_chatbot/app.py
```

## Tests

```bash
python -m pytest module_01_local_llm_chatbot/tests/ -v
```
