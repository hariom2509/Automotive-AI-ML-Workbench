# Execution Guide

## Prerequisites

- **Python:** 3.11+
- **Local LLM (Task 1):** Start the Ollama desktop app (or run `ollama serve` in a separate terminal), then pull the model once with `ollama pull mistral:latest` (skip starting a server if Ollama is already running in the background).
- **Hardware:** NVIDIA RTX 4060 8GB (GPU acceleration via Ollama / PyTorch when available).

## Running Each Task

### Task 1 — Local LLM Chatbot
```bash
pip install -r Task_1_Chatbot/requirements.txt
streamlit run Task_1_Chatbot/app.py
```

### Task 2 — Binary Classification
```bash
pip install -r Task_2_Classification/requirements.txt
python Task_2_Classification/main.py
```
Outputs are written to `Task_2_Classification/results/` (`cv_comparison.json`, `evaluation_report.json`, `confusion_matrix.png`, `roc_curve.png`) and `Task_2_Classification/models/best_model.joblib`.

### Task 3 — Semantic Part Similarity
```bash
pip install -r Task_3_Part_Similarity/requirements.txt
python Task_3_Part_Similarity/main.py
```
Outputs are written to `Task_3_Part_Similarity/results/` (`eda_summary.json`, `alternatives.csv`).

### Task 4 — Timestamp Hour Difference
```bash
python Task_4_Time_Difference/main.py "2022/02/15 00:05" "2022/02/15 01:00"
```

### Task 5 — Business Hours Calculator
```bash
python Task_5_Business_Hours/main.py "2022/02/18 16:00" "2022/02/21 10:00"
```

## Running All Unit Tests

```bash
python -m pytest -v
```

