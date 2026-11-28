# Technical Decisions

## Hardware & Local Runtime
- **GPU:** NVIDIA RTX 4060 (8GB VRAM)
- **Local LLM Server:** Ollama at `http://localhost:11434`
- **Python Environment:** Python 3.11.4

## Task 1 — Local LLM Chatbot
- **Model (`mistral:latest`):** Fits comfortably in 8GB VRAM with fast token generation and strong instruction-following.
- **UI (`streamlit`):** Rapid, clean chat interface with `st.chat_message`, `st.chat_input`, `st.write_stream`, and sidebar parameter controls.
- **HTTP Client (`requests`):** Direct streaming via Ollama's `/api/chat` NDJSON endpoint avoids heavy SDK lock-in and keeps error handling (`OllamaConnectionError`) explicit.

## Task 2 — Binary Classification
- **Leakage-Free `Pipeline` + `ColumnTransformer`:** Median/mode imputation, `StandardScaler`, and `OneHotEncoder(handle_unknown="ignore")` are fit strictly inside each CV fold and on `X_train` only.
- **Class Imbalance Handling:** Used `class_weight="balanced"` across `LogisticRegression`, `RandomForestClassifier`, and `HistGradientBoostingClassifier` (with `XGBClassifier` supported when `xgboost` is installed) and evaluated with `StratifiedKFold(n_splits=5)` using ROC-AUC, F1, and PR-AUC.
- **Selected Model:** `RandomForestClassifier` achieved the highest 5-fold CV ROC-AUC (`1.0000`) and held-out test ROC-AUC (`1.0000`, accuracy `0.9824`, F1 `0.9906`).

## Task 3 — Semantic Part Similarity
- **Embedding Model (`all-MiniLM-L6-v2`):** Lightweight (384-dim), runs 100% locally via `sentence-transformers`, and captures short technical phrase semantics well.
- **Exact Cosine Similarity (`np.dot`):** With 663 indexable parts, L2-normalized matrix dot product is exact and completes in milliseconds without needing an approximate index like FAISS.
- **Chatbot Integration:** Regex detection (`\b([A-Za-z]\d+)\b`) routes known part IDs deterministically to `PartsSimilarityTool`, eliminating LLM hallucination of part IDs or scores.

## Tasks 4 & 5 — Timestamp & Business Hours
- **Standard Library Only:** Implemented with Python's `datetime` module for zero-dependency reliability.
- **Rounding Convention:** Both tasks use Python's `round()` (round-half-to-even / banker's rounding).
- **Task 5 Interval Overlap:** Instead of complex state-machine branching, each weekday in `[start_date, end_date]` computes `max(09:00, start_dt)` to `min(17:00, end_dt)`, handling all boundary conditions uniformly.
