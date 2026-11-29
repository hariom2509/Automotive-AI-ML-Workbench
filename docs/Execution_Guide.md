# Execution Guide

## Prerequisites

- **Python:** 3.11+
- **Local LLM (Module 01 / BMW Task 1):** Start the Ollama desktop app (or run `ollama serve` in a separate terminal), then pull the model once with `ollama pull mistral:latest` (skip starting a server if Ollama is already running in the background).

## Running Each Module

### Module 01 — Local LLM Chatbot (BMW Task 1)
```bash
pip install -r module_01_local_llm_chatbot/requirements.txt
streamlit run module_01_local_llm_chatbot/app.py
```

### Module 02 — Binary Classification (BMW Task 2)
```bash
pip install -r module_02_binary_classification/requirements.txt
python module_02_binary_classification/main.py
```
Outputs are written to `module_02_binary_classification/results/` (`cv_comparison.json`, `evaluation_report.json`, `confusion_matrix.png`, `roc_curve.png`) and `module_02_binary_classification/models/best_model.joblib`.

### Module 03 — Semantic Part Similarity (BMW Task 3)
```bash
pip install -r module_03_semantic_part_similarity/requirements.txt
python module_03_semantic_part_similarity/main.py
```
Outputs are written to `module_03_semantic_part_similarity/results/` (`eda_summary.json`, `alternatives.csv`, `similarity_quality_review.md`).

### Module 04 — Timestamp Hour Difference (BMW Task 4)
```bash
python module_04_time_difference/main.py "2022/02/15 00:05" "2022/02/15 01:00"
```

### Module 05 — Business Hours Calculator (BMW Task 5)
```bash
python module_05_business_hours/main.py "2022/02/18 16:00" "2022/02/21 10:00"
```

## Running All Unit Tests

```bash
python -m pytest -v
```
