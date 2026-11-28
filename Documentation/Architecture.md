# System Architecture

## Repository Layout

```text
bmw_tasks/
├── Task_1_Chatbot/           # Streamlit UI + Ollama HTTP client
├── Task_2_Classification/    # Tabular merge, sklearn Pipeline, 5-fold CV, evaluation
├── Task_3_Part_Similarity/   # Parts EDA, all-MiniLM-L6-v2 embeddings, cosine search, chatbot tool
├── Task_4_Time_Difference/   # Rounded timestamp hour difference
├── Task_5_Business_Hours/    # Weekday 09:00-17:00 business hours calculator
└── Documentation/            # Design rationale, findings, execution guide
```

## Task 1 + Task 3 Integration Flow

```text
User Message (Streamlit chat_input)
        │
        ▼
PartsSimilarityTool.handle_query(user_input)
  ├── Regex matches known Part ID (e.g. \b[A-Za-z]\d+\b in Parts.csv)
  │     └── Returns deterministic Top-5 Markdown table (bypasses LLM)
  └── No known Part ID detected
        └── Streams response from Ollama (/api/chat, mistral:latest)
```

### Why Deterministic Tool Routing?
- Prevents LLM hallucination of part IDs, descriptions, or similarity scores.
- Keeps conversational queries natural via local `mistral:latest` streaming.
- Zero external API calls: both `mistral:latest` (Ollama) and `all-MiniLM-L6-v2` (SentenceTransformers) execute locally.
