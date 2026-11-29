# System Architecture

## Repository Layout (Tasks 1–5 Mapping)

```text
bmw_tasks/
├── module_01_local_llm_chatbot/        # BMW Task 1: Streamlit UI + Ollama HTTP client
├── module_02_binary_classification/    # BMW Task 2: Deduplicated merge, group-aware split/CV
├── module_03_semantic_part_similarity/ # BMW Task 3: Parts EDA, all-MiniLM-L6-v2, chatbot tool
├── module_04_time_difference/          # BMW Task 4: Rounded timestamp hour difference
├── module_05_business_hours/           # BMW Task 5: Weekday 09:00-17:00 business hours
└── docs/                               # Design rationale, findings, execution guide, summary
```

## Task 1 + Task 3 Integration Flow

```text
User Message (Streamlit chat_input)
        │
        ▼
PartsSimilarityTool.handle_query(user_input)
  ├── Similarity/alternative intent OR bare Part ID (\b[A-Za-z]\d+\b)
  │     └── Returns deterministic Top-5 Markdown table + compatibility disclaimer
  └── General question (even if a Part ID is mentioned)
        └── Streams response from Ollama (/api/chat, mistral:latest)
```

### Graceful Degradation
If `PartsSimilarityTool` fails to initialize (e.g. missing model weights), `module_01_local_llm_chatbot/app.py` logs the exception and renders a `st.warning(...)` banner while keeping normal Ollama chat operational.
