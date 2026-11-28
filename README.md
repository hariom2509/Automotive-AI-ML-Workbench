# BMW AI/ML Technical Assessment

Local Python workspace containing solutions for all five assessment tasks, organized into self-contained subfolders with unit tests and documentation.

## Repository Structure

```text
bmw_tasks/
├── Task_1_Chatbot/           # Local LLM chatbot (Ollama + Streamlit)
├── Task_2_Classification/    # Binary classification on merged table_1 + table_2
├── Task_3_Part_Similarity/   # Semantic part similarity (all-MiniLM-L6-v2) + Task 1 integration
├── Task_4_Time_Difference/   # Rounded hour difference calculator
├── Task_5_Business_Hours/    # Weekday 09:00-17:00 business hours calculator
└── Documentation/            # Technical decisions, architecture, findings, execution guide
```

## Task Priority & Status

1. **Task 1 (Priority)** — `Task_1_Chatbot/`: Local Ollama (`mistral:latest`) + Streamlit UI
2. **Task 3 (Priority)** — `Task_3_Part_Similarity/`: `Parts.csv` EDA, semantic embeddings, top-5 alternatives, chatbot tool integration
3. **Task 2** — `Task_2_Classification/`: Merged `table_1.csv` & `table_2.csv` binary classification (`Type`)
4. **Task 4** — `Task_4_Time_Difference/`: Timestamp hour difference (`%Y/%m/%d %H:%M`)
5. **Task 5** — `Task_5_Business_Hours/`: Business hours (Mon–Fri, 09:00–17:00)

## Local Environment

- **OS:** Windows
- **Python:** 3.11+
- **Local LLM:** Ollama (`http://localhost:11434`, `mistral:latest`) on RTX 4060 8GB
- **Version Control:** Local Git repository only (not published to any remote platform)
