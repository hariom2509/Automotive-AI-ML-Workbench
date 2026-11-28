# BMW AI/ML Technical Assessment

A self-contained, local-first Python repository containing solutions, unit tests, and documentation for all five assessment tasks.

- **Environment:** Windows | Python 3.11.4 | NVIDIA RTX 4060 (8GB VRAM)
- **Local LLM Inference:** Ollama (`http://localhost:11434`, `mistral:latest`)
- **Version Control:** Local Git repository only (not published to any remote platform)
- **Test Suite:** 35 unit tests passing via `python -m pytest -v`

---

## Repository Structure

```text
bmw_tasks/
├── Task_1_Chatbot/                 # Local LLM chatbot (Ollama + Streamlit)
│   ├── app.py                      # Streamlit UI & Task 3 deterministic tool routing
│   ├── inference.py                # Ollama /api/chat (streaming & complete) + /api/tags
│   ├── config.py                   # Model, temperature, token, timeout, URL constants
│   ├── components/
│   │   ├── chat_ui.py              # Chat message & history rendering
│   │   └── sidebar.py              # Local inference badge, sliders, model selector, reset
│   ├── tests/                      # 7 unit tests (config + mocked Ollama inference)
│   ├── requirements.txt
│   └── README.md
│
├── Task_2_Classification/          # Binary classification on merged table_1 + table_2
│   ├── data/                       # table_1.csv (4,070 rows), table_2.csv (4,070 rows)
│   ├── data_loader.py              # Deduplication on ID + inner join + merge report
│   ├── preprocessing.py            # Leakage-free ColumnTransformer + target encoding
│   ├── train.py                    # 5-fold StratifiedKFold CV (LR, RF, HistGB/XGB)
│   ├── evaluate.py                 # Metrics JSON + Confusion Matrix & ROC plots
│   ├── main.py                     # End-to-end CLI pipeline
│   ├── config.py                   # Paths, seed, split ratio, feature columns
│   ├── models/                     # Saved best_model.joblib & preprocessor.joblib
│   ├── results/                    # cv_comparison.json, evaluation_report.json, PNG plots
│   ├── tests/                      # 4 unit tests (merge integrity, no-leakage preprocessing)
│   ├── requirements.txt
│   └── README.md
│
├── Task_3_Part_Similarity/         # Semantic part similarity + Task 1 integration
│   ├── data/                       # Parts.csv (998 parts, 32 columns)
│   ├── data_loader.py              # Descriptive analysis (EDA) & CSV loader
│   ├── preprocessing.py            # Unit-preserving text normalization & empty split
│   ├── embedding_engine.py         # Local SentenceTransformer (all-MiniLM-L6-v2)
│   ├── similarity_engine.py        # L2-normalized dot-product cosine top-5 search
│   ├── chatbot_integration.py      # PartsSimilarityTool for Task 1 Streamlit app
│   ├── main.py                     # CLI: EDA -> clean -> embed -> search -> export CSV
│   ├── config.py                   # Model name, top_k=5, batch size, paths
│   ├── results/                    # eda_summary.json & alternatives.csv (3,650 rows)
│   ├── tests/                      # 5 unit tests (cleaning, similarity, chatbot tool)
│   ├── requirements.txt
│   └── README.md
│
├── Task_4_Time_Difference/         # Rounded timestamp hour difference
│   ├── time_utils.py               # calculate_hour_difference(start, end) -> int
│   ├── main.py                     # CLI demo
│   ├── tests/                      # 8 unit tests
│   └── README.md
│
├── Task_5_Business_Hours/          # Weekday 09:00-17:00 business hours calculator
│   ├── business_hours.py           # calculate_business_hours(start, end) -> int
│   ├── main.py                     # CLI demo
│   ├── tests/                      # 10 unit tests
│   └── README.md
│
├── Documentation/
│   ├── Architecture.md             # Repo layout & Task 1 + Task 3 integration flow
│   ├── Challenges_and_Findings.md  # Data quality findings & edge-case rationale
│   ├── Execution_Guide.md          # Setup, run commands, and test commands
│   └── Technical_Decisions.md      # Model, library, and pipeline justifications
│
├── pytest.ini                      # Configures --import-mode=importlib & pythonpath=.
└── .gitignore
```

---

## Task Overview & Results

### Task 1 — Local LLM Chatbot (`Task_1_Chatbot/`) *(Priority)*
A privacy-preserving conversational interface running 100% locally on **Ollama** (`mistral:latest`) with a **Streamlit** frontend.
- **Key Features:** NDJSON token streaming (`/api/chat`), live model discovery (`/api/tags`), connection health indicator, sidebar controls for model, temperature (`0.0–1.0`), and max tokens (`64–2048`), plus explicit `OllamaConnectionError` handling.
- **Task 3 Integration:** Incoming messages are first checked by `PartsSimilarityTool.handle_query()`. It invokes the similarity engine only when the user requests similar/alternative parts (keywords such as `similar`, `alternative`, `replace`, `substitute`, `equivalent`, `compare`) or enters a bare part ID (e.g. `A12`), so general questions mentioning a part ID still route to the LLM.

```bash
# 1. Start Ollama (Option A: launch the Ollama desktop app;
#    Option B: run `ollama serve` in a separate terminal)
#    Skip if Ollama is already running in the background.

# 2. Pull the model (first time only, while Ollama is running)
ollama pull mistral:latest

# 3. Install dependencies and launch the Streamlit UI
pip install -r Task_1_Chatbot/requirements.txt
streamlit run Task_1_Chatbot/app.py
```

---

### Task 2 — Binary Classification (`Task_2_Classification/`)
Predicts binary target `Type` (`n` -> `0`, `y` -> `1`) from joined `table_1.csv` and `table_2.csv`.
- **Data Findings:**
  - Both tables contain `4,070` rows, including `370` exact duplicate rows (`3,700` unique `ID`s). Deduplicating on `ID` before inner-joining prevents a many-to-many join expansion (`4,475` rows) and avoids train/test leakage.
  - Severe class imbalance in `Type` (`y`: `3,764` vs `n`: `306` in raw `table_2.csv`, ~12.3:1).
- **Methodology:** `ColumnTransformer` (median/mode imputation, `StandardScaler`, `OneHotEncoder`) inside a scikit-learn `Pipeline`, evaluated with 5-fold `StratifiedKFold` and `class_weight="balanced"`.
- **5-Fold CV Comparison:**
  - `LogisticRegression`: ROC-AUC `0.9382` | F1 `0.9520` | PR-AUC `0.9943`
  - `HistGradientBoosting`: ROC-AUC `0.9774` | F1 `0.9929` | PR-AUC `0.9971`
  - **`RandomForest` (Selected):** ROC-AUC `1.0000` | F1 `0.9922` | PR-AUC `1.0000`
- **Held-Out Test Set (`740` samples; `685` `y`, `55` `n`):**
  - **Overall / Majority (`y`):** Accuracy `0.9824` | Precision `0.9814` | Recall `1.0000` | F1 `0.9906` | ROC-AUC `1.0000` | PR-AUC `1.0000`
  - **Minority Class (`n`):** Precision `1.0000` | Recall `0.7636` (`42 / 55`) | F1 `0.8660` | **Macro-F1:** `0.9283`
  - **Leakage Verification:** `ID` is excluded from features, `ColumnTransformer` is fit strictly inside CV folds and `X_train`, and duplicate `ID`s (`370` per table) are removed prior to splitting. Note that `ROC-AUC = 1.0000` reflects clean probability ranking by the Random Forest ensemble (`VOL`, `TRE`, `POUG`, `CDx`, `UKL` all contribute), while at the default `0.5` threshold `13` minority-class (`n`) samples are misclassified as `y`.

```bash
pip install -r Task_2_Classification/requirements.txt
python Task_2_Classification/main.py
```

---

### Task 3 — Semantic Part Similarity (`Task_3_Part_Similarity/`) *(Priority)*
Finds the top-5 most similar alternative parts for each part in `Parts.csv` based on `DESCRIPTION`.
- **Descriptive Analysis (`Parts.csv`, 998 rows × 32 columns):**
  - `335` rows (`33.57%`) have an empty `DESCRIPTION` — excluded from the similarity index and flagged as `NO_DESCRIPTION` in `results/alternatives.csv`.
  - `81` non-empty descriptions are exact duplicates across distinct part IDs — retained in the index so identical specs match at `1.0` similarity.
  - Descriptions mix free text with compact ratings (`5x20mm`, `250VAC`, `1.6A`), so normalization preserves alphanumeric tokens and units.
- **Methodology:** Local `sentence-transformers` (`all-MiniLM-L6-v2`, 384-dim L2-normalized embeddings) with exact cosine similarity (`np.dot`), excluding self-matches.
- **Output:** `3,650` rows (`663` indexed parts × `5` alternatives + `335` `NO_DESCRIPTION` entries) saved to `Task_3_Part_Similarity/results/alternatives.csv`, with `match_type` tagging (`exact_description` vs `semantic`).

```bash
pip install -r Task_3_Part_Similarity/requirements.txt
python Task_3_Part_Similarity/main.py
```

---

### Task 4 — Timestamp Hour Difference (`Task_4_Time_Difference/`)
Computes the rounded absolute hour difference between two `%Y/%m/%d %H:%M` timestamps using Python's standard `round()` (banker's rounding / half-to-even).
- Example: `2022/02/15 00:05` -> `2022/02/15 01:00` returns `1`.

```bash
python Task_4_Time_Difference/main.py "2022/02/15 00:05" "2022/02/15 01:00"
```

---

### Task 5 — Business Hours Calculator (`Task_5_Business_Hours/`)
Expands Task 4 to count only weekday working hours (**Monday–Friday, 09:00–17:00**).
- Computes per-weekday interval overlap (`max(09:00, start)` to `min(17:00, end)`), handling out-of-hours clamping and weekends uniformly.
- Reversed timestamps (`end < start`) raise `ValueError`; equal timestamps return `0`.
- Example: `2022/02/18 16:00` (Fri) -> `2022/02/21 10:00` (Mon) returns `2`.

```bash
python Task_5_Business_Hours/main.py "2022/02/18 16:00" "2022/02/21 10:00"
```

---

## Testing

Run the complete test suite across all five tasks from the repository root:

```bash
python -m pytest -v
```

Latest run: **35 passed** (Task 1: 7, Task 2: 4, Task 3: 5, Task 4: 8, Task 5: 11).

---

## Documentation

Further details on architecture, data findings, hardware setup, and methodology are in `Documentation/`:
- [Architecture.md](Documentation/Architecture.md)
- [Technical_Decisions.md](Documentation/Technical_Decisions.md)
- [Challenges_and_Findings.md](Documentation/Challenges_and_Findings.md)
- [Execution_Guide.md](Documentation/Execution_Guide.md)
