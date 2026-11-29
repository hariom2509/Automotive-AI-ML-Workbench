# Technical Decisions

## Hardware & Local Runtime
- **GPU Observed (`nvidia-smi`):** NVIDIA GeForce RTX 4060 Laptop GPU (8,188 MiB VRAM; 1,008 MiB used at idle).
- **Local LLM Server:** Ollama at `http://localhost:11434` (`mistral:latest`). Note: Live `ollama ps` GPU-offload verification could not be completed during automated checks because the Ollama daemon was not active; verify interactively with `ollama ps` during live Streamlit inference.
- **Python Environment:** Python 3.11.4

## Module 01 — Local LLM Chatbot (BMW Task 1)
- **Model (`mistral:latest`):** Fits within 8GB VRAM for local inference.
- **UI (`streamlit`):** Clean chat interface with `st.chat_message`, `st.chat_input`, `st.write_stream`, and sidebar parameter controls.
- **HTTP Client (`requests`):** Direct streaming via Ollama's `/api/chat` NDJSON endpoint avoids heavy SDK lock-in and keeps `OllamaConnectionError` handling and Module 03 graceful degradation explicit.

## Module 02 — Binary Classification (BMW Task 2)
- **Leakage-Free `Pipeline` + `ColumnTransformer`:** Median/mode imputation, `StandardScaler`, and `OneHotEncoder(handle_unknown="ignore")` are fit strictly inside each CV fold and on `X_train` only.
- **Group-Aware Split & CV (`StratifiedGroupKFold`):** Grouping by collision-free multi-column feature groups (`groupby(..., dropna=False).ngroup()`) guarantees zero identical feature patterns span train/test or CV folds.
- **Class Imbalance Handling:** Used `class_weight="balanced"` across `LogisticRegression`, `RandomForestClassifier`, and `HistGradientBoostingClassifier` (with `XGBClassifier` supported when `xgboost` is installed).
- **Selected Model:** `RandomForestClassifier` achieved the highest 5-fold group-aware CV ROC-AUC (`0.9167`) and achieved **ROC-AUC `0.9438`**, **PR-AUC `0.9952`**, **Minority (`n`) Recall `0.8909`**, and **Macro-F1 `0.8021`** on the untouched group-aware held-out test set (`743` samples).

## Module 03 — Semantic Part Similarity (BMW Task 3)
- **Embedding Model (`all-MiniLM-L6-v2`):** Lightweight (384-dim), runs 100% locally via `sentence-transformers`, and captures short technical phrase semantics well.
- **Exact Cosine Similarity (`np.dot`):** With 663 indexable parts, L2-normalized matrix dot product is exact and completes in milliseconds without needing FAISS or a vector DB.
- **Chatbot Integration:** Intent-aware regex detection (`\b([A-Za-z]\d+)\b` + similarity keywords or bare ID) routes part-alternative requests deterministically to `PartsSimilarityTool`, with an explicit compatibility disclaimer.

## Modules 04 & 05 — Timestamp & Business Hours (BMW Tasks 4 & 5)
- **Standard Library Only:** Implemented with Python's `datetime` module for zero-dependency reliability.
- **Rounding Convention:** Both modules use Python's `round()` (round-half-to-even / banker's rounding).
- **Module 05 Interval Overlap:** Each weekday in `[start_date, end_date]` computes `max(09:00, start_dt)` to `min(17:00, end_dt)`, handling all boundary conditions uniformly.
