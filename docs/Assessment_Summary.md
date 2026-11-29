# Automotive AI/ML Workbench — Assessment Summary

## 1. Module 01 — Local LLM Chatbot (BMW Task 1)
- **Objective:** Build a user-friendly, local LLM chatbot without relying on cloud APIs, and maintain a local-only Git workflow.
- **Approach & Rationale:** Deployed **Ollama** (`mistral:latest`) behind a **Streamlit** UI with a direct `requests` client for NDJSON token streaming (`/api/chat`) and live model discovery (`/api/tags`). Direct HTTP streaming avoids heavy framework overhead and keeps error handling (`OllamaConnectionError`) explicit.
- **Challenges & Outcomes:** Added graceful degradation for the integrated Module 03 tool: if `PartsSimilarityTool` fails to load, `app.py` logs the error and displays a `st.warning` while keeping normal LLM chat operational.
- **Limitations & Future Work:** Unit tests mock Ollama HTTP responses; live streaming requires a running Ollama server.

## 2. Module 02 — Binary Classification (BMW Task 2)
- **Objective:** Predict binary target `Type` (`n` = 0, `y` = 1) by joining `table_1.csv` and `table_2.csv` on `ID`.
- **Approach & Rationale:** Built a leakage-free scikit-learn `Pipeline` (`ColumnTransformer` with median/mode imputation, `StandardScaler`, `OneHotEncoder(handle_unknown="ignore")`) comparing `LogisticRegression`, `RandomForestClassifier`, and `HistGradientBoostingClassifier` with `class_weight="balanced"` (12.3:1 imbalance).
- **Challenges & Key Discovery:**
  1. Both tables (`4,070` rows) contain **370 exact duplicate rows** (`3,700` unique `ID`s). Added conflicting-ID validation, deduplication, and `validate="one_to_one"` merge enforcement.
  2. Even after deduplicating `ID`, the `3,700` records span only **`490` unique feature combinations**. Using **`StratifiedGroupKFold` for both the held-out test split (`2,957` train / `743` test, `0` group overlap) and 5-fold CV** ensures identical feature patterns never leak across splits.
- **Outcomes:** Under group-aware CV on the training split, `RandomForest` achieved the highest ROC-AUC (`0.9167`, Macro-F1 `0.7395`) vs `LogisticRegression` (`0.9156`) and `HistGradientBoosting` (`0.9107`). On the untouched group-aware test set (`743` samples), `RandomForest` achieved **ROC-AUC `0.9438`**, **PR-AUC `0.9952`**, **Accuracy `0.9273`**, **Minority (`n`) Recall `0.8909` (`49 / 55`)**, **Minority (`n`) Precision `0.5052`**, **Minority (`n`) F1 `0.6447`**, and **Macro-F1 `0.8021`**.
- **Limitations & Future Work:** Tune the probability decision threshold based on the business cost of false positives vs. false negatives on `n`.

## 3. Module 03 — Semantic Part Similarity & Chatbot Integration (BMW Task 3)
- **Objective:** Perform EDA on `Parts.csv`, find top-5 similar alternatives per part using `DESCRIPTION`, and integrate into Module 01.
- **Approach & Rationale:** Used local `sentence-transformers` (`all-MiniLM-L6-v2`, 384-dim L2-normalized embeddings) with exact `np.dot` cosine similarity—fast and exact for `663` parts without needing FAISS or a vector DB. Integrated via `PartsSimilarityTool` in Module 01 with **intent-aware regex routing**.
- **Challenges & Outcomes:** Excluded `335` missing descriptions (`NO_DESCRIPTION`), tagged `81` duplicate descriptions via `match_type` (`exact_description` vs `semantic`), and documented a 15-part qualitative review (`results/similarity_quality_review.md`) with an explicit compatibility disclaimer.
- **Limitations & Future Work:** Dense embeddings rank different current ratings (e.g. `1.6A` vs `8A`) highly; production deployment should add a second-stage structured spec filter.

## 4. Modules 04 & 05 — Timestamp & Business Hours Utilities (BMW Tasks 4 & 5)
- **Objective:** Compute rounded hour differences (Task 4) and weekday `09:00–17:00` business hours (Task 5) for `%Y/%m/%d %H:%M` timestamps.
- **Approach & Rationale:** Pure Python `datetime` implementation. Module 05 sums per-weekday overlap (`max(09:00, start)` to `min(17:00, end)`), handling out-of-hours clamping and weekends uniformly.
- **Decisions & Limitations:** Both modules use Python's `round()` (banker's rounding); Module 04 returns absolute difference, while Module 05 raises `ValueError` for `end < start`. Public holidays are not modeled.
