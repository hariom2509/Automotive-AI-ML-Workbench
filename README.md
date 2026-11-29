# Automotive AI/ML Workbench

A local-first Python workbench containing implementations, automated unit tests, generated artifacts, and technical documentation for a five-part AI/ML technical coding assessment.

- **Assessment Timeline:** Shared **26 November** · Submission **29 November EOD** (ZIP archive with documentation)
- **Machine & Environment:** Windows | Python 3.11.4 | NVIDIA GeForce RTX 4060 Laptop GPU (8,188 MiB VRAM)
- **Version Control:** Local Git repository only (not published to any remote platform)
- **Test Status:** **38 / 38 unit tests passing** (`python -m pytest -v`)

---

## A. Project Overview

The assessment evaluates end-to-end engineering across local LLM deployment, imbalanced tabular classification, semantic text similarity, and deterministic date/time utilities.

| Task | Module Folder | Summary |
|---|---|---|
| **Task 1 (Priority)** | `module_01_local_llm_chatbot/` | Local LLM chatbot using Ollama (`mistral:latest`), HTTP streaming, and Streamlit UI |
| **Task 2** | `module_02_binary_classification/` | Binary classification of `Type` from joined `table_1.csv` & `table_2.csv` with group-aware evaluation |
| **Task 3 (Priority)** | `module_03_semantic_part_similarity/` | Exploratory analysis of `Parts.csv`, top-5 cosine similarity (`all-MiniLM-L6-v2`), and Task 1 integration |
| **Task 4** | `module_04_time_difference/` | Rounded absolute hour difference between `%Y/%m/%d %H:%M` timestamps |
| **Task 5** | `module_05_business_hours/` | Weekday (`Mon–Fri`, `09:00–17:00`) business-hours calculator |

---

## B. Assessment Requirements

Per `task-description.txt`:
1. **Task 1 (Priority):** Build a user-friendly local LLM chatbot (preferring GPU acceleration where available, documenting machine details, justifying model/package choices, and maintaining a local-only Git repository).
2. **Task 2:** Perform binary classification on target column `Type` by combining `table_1.csv` and `table_2.csv` on `ID`.
3. **Task 3 (Priority):** Provide a descriptive analysis of `Parts.csv` highlighting 2–3 data findings/difficulties and how they are handled, retrieve 5 similar alternative parts per part based on `DESCRIPTION`, justify the approach, and design/implement integration into the Task 1 chatbot.
4. **Task 4:** Compute the rounded full-hour difference between two `%Y/%m/%d %H:%M` timestamps (e.g. `2022/02/15 00:05` and `2022/02/15 01:00` -> `1 hour`).
5. **Task 5:** Extend Task 4 to count only weekday hours between `09:00` and `17:00`.

*Note: Although the prompt introduction refers to "four tasks", five numbered tasks (1–5) are specified and all five are implemented.*

---

## C. Project Architecture

### Module 01 + Module 03 (Chatbot & Part-Similarity Integration)

```mermaid
flowchart LR
    U["User Input (Streamlit chat_input)"] --> R{"PartsSimilarityTool.handle_query()"}
    R -- "Similarity intent OR bare Part ID" --> S["SimilarityEngine (all-MiniLM-L6-v2 + np.dot)"]
    S --> T["Top-5 Markdown Table + Compatibility Disclaimer"]
    R -- "General question" --> O["Ollama API (/api/chat, mistral:latest, stream=True)"]
    O --> C["Streamed Assistant Reply"]
```

### Module 02 (Group-Aware Binary Classification Pipeline)

```mermaid
flowchart LR
    D["table_1.csv + table_2.csv"] --> M["merge_tables(): conflict check, dedup ID, one_to_one join"]
    M --> G["split_group_aware(): StratifiedGroupKFold on feature combinations"]
    G --> TR["Training Set (2,957 rows, 392 groups)"]
    G --> TE["Held-out Test Set (743 rows, 98 groups, 0 overlap)"]
    TR --> CV["5-Fold StratifiedGroupKFold CV (LR, RF, HistGB)"]
    CV --> SEL["Select Best by Group CV ROC-AUC -> Refit on Train"]
    SEL --> EV["Single Evaluation on Untouched Test Set"]
```

---

## D. Task-wise Implementation

### 1. Module 01 — Local LLM Chatbot (`module_01_local_llm_chatbot/`)
- **Problem Statement:** Serve a local LLM through an interactive UI without cloud APIs.
- **Approach & Components:**
  - `config.py`: Centralizes `OLLAMA_BASE_URL` (`http://localhost:11434`), `DEFAULT_MODEL` (`mistral:latest`), `DEFAULT_TEMP` (`0.7`), `DEFAULT_MAX_TOKENS` (`512`), `REQUEST_TIMEOUT` (`60s`), and `SYSTEM_PROMPT`.
  - `inference.py`: Lightweight `requests` client implementing `check_connection()`, `list_models()` (`/api/tags`), NDJSON `chat_stream()`, non-streaming `chat_complete()`, and explicit `OllamaConnectionError`.
  - `components/sidebar.py` & `components/chat_ui.py`: Displays local-inference status, dynamic model dropdown, temperature (`0.0–1.0`) and max-token (`64–2048`) sliders, and conversation reset.
  - `app.py`: Initializes `PartsSimilarityTool` via `@st.cache_resource` with graceful degradation—if initialization fails, the exception is logged and surfaced via `st.warning` while normal LLM chat remains available.
- **Libraries:** `streamlit` (UI) and `requests` (direct HTTP streaming without SDK lock-in).
- **Limitations:** Automated tests mock HTTP calls to Ollama; live streaming requires the Ollama service to be running locally.

### 2. Module 02 — Binary Classification (`module_02_binary_classification/`)
- **Problem Statement:** Join `table_1.csv` and `table_2.csv` on `ID` and classify binary `Type` (`n` -> `0`, `y` -> `1`).
- **Approach & Components:**
  - `data_loader.py`: Validates against conflicting duplicate IDs (raises `ValueError`), deduplicates exact duplicate rows (`370` per table), reports unmatched IDs, and enforces `pd.merge(..., validate="one_to_one")`.
  - `preprocessing.py`: Builds a `ColumnTransformer` (`SimpleImputer(median) + StandardScaler` for numeric columns `UKL, CDx, NKJUD, LPI, TRE, OIN, POUG`; `SimpleImputer(most_frequent) + OneHotEncoder(handle_unknown="ignore")` for categorical columns `GJAH, ZIK, HUI, ERZ, BJZHD, BJKG, ZUB, VOL, UIO, VBNM`). `ID` is excluded from features.
  - `train.py`: Uses `groupby(list(X.columns), dropna=False, sort=False).ngroup()` to assign collision-free group IDs to identical feature combinations, then runs `StratifiedGroupKFold` for both the held-out test split and 5-fold CV across `LogisticRegression`, `RandomForestClassifier`, and `HistGradientBoostingClassifier` (all with `class_weight="balanced"`; `XGBClassifier` is used if installed, otherwise `HistGradientBoostingClassifier`).
  - `evaluate.py`: Computes accuracy, majority/minority precision/recall/F1, macro-F1, ROC-AUC, PR-AUC, confusion matrix, and saves JSON + PNG plots.
- **Limitations:** High feature-pattern repetition in the dataset (`490` unique patterns across `3,700` rows) limits the effective sample size of distinct feature combinations.

### 3. Module 03 — Semantic Part Similarity (`module_03_semantic_part_similarity/`)
- **Problem Statement:** Analyze `Parts.csv`, retrieve top-5 similar parts per part using `DESCRIPTION`, and integrate into the chatbot.
- **Approach & Components:**
  - `data_loader.py`: Computes EDA metrics (`analyze_parts`).
  - `preprocessing.py`: `clean_description()` lowercases and normalizes whitespace/edge punctuation while preserving technical units (`5x20mm`, `250VAC`, `1.6A`); `split_indexed_and_missing()` separates empty-description parts.
  - `embedding_engine.py`: Encodes non-empty descriptions locally with `SentenceTransformer("all-MiniLM-L6-v2")` (`float32`, L2-normalized).
  - `similarity_engine.py`: Computes exact cosine similarity via `np.dot`, masks self-match (`-np.inf`), returns top-5 matches, and tags `match_type` (`exact_description` vs `semantic`).
  - `chatbot_integration.py`: `PartsSimilarityTool` uses regex `\b([A-Za-z]\d+)\b` combined with similarity-intent keywords (`similar`, `alternative`, `replace`, `substitute`, `equivalent`, `match`, `compare`, `like`) or bare part-ID input to route deterministically without LLM hallucination, appending a compatibility disclaimer.
- **Limitations:** Text embeddings do not enforce numerical electrical/mechanical constraints (e.g. `1.6A` vs `8A` fuse ratings).

### 4. Module 04 — Timestamp Difference (`module_04_time_difference/`)
- **Implementation:** `time_utils.py` parses `%Y/%m/%d %H:%M` via `datetime.strptime`, validates string format (raising `ValueError` on invalid input), computes `abs((end_dt - start_dt).total_seconds()) / 3600.0`, and rounds with Python's `round()` (round-half-to-even / banker's rounding). Reversed timestamps return a positive rounded integer.

### 5. Module 05 — Business Hours (`module_05_business_hours/`)
- **Implementation:** `business_hours.py` iterates calendar days from `start_dt.date()` to `end_dt.date()`, skips weekends (`weekday() >= 5`), computes each weekday's overlap with `[09:00, 17:00]` (`max(09:00, start_dt)` to `min(17:00, end_dt)`), sums seconds, and rounds with `round()`. Equal timestamps return `0`; `end < start` raises `ValueError`.
- **Limitations:** Public holidays are not modeled; all weekdays are treated as working days.

---

## E. Technical Decisions and Rationale

| Decision | What I used | Why I selected it |
|---|---|---|
| Local LLM runtime | Ollama + `mistral:latest` | Ollama provides a local HTTP inference interface; Mistral runs locally with GPU acceleration available depending on hardware and runtime configuration |
| Chatbot UI & client | `streamlit` + `requests` | Minimal boilerplate with direct NDJSON streaming and explicit error handling |
| Classification split & CV | `StratifiedGroupKFold` (multi-column `groupby`) | Prevents `92.6%` repeated feature-pattern overlap between train/test and CV folds |
| Imbalance handling | `class_weight="balanced"` + minority/macro metrics | Addresses `12.3:1` class imbalance without synthetic resampling inside CV |
| Part embeddings | `all-MiniLM-L6-v2` (384-dim) | Compact, local, fast on CPU/GPU, and strong on short technical phrases |
| Similarity search | Exact `np.dot` on L2-normalized vectors | Exact and sub-second for 663 parts; avoids unnecessary FAISS/vector-DB complexity |
| Chatbot tool routing | Intent-aware regex + deterministic lookup | Prevents LLM hallucination of part IDs/scores and avoids hijacking general questions |
| Date/time utilities | Python stdlib `datetime` | Zero external dependencies and uniform interval-overlap logic |

---

## F. Results and Evaluation

### Module 02 — Binary Classification (`module_02_binary_classification/results/`)
- **Dataset:** `table_1.csv` (`4,070` rows) & `table_2.csv` (`4,070` rows) -> `3,700` unique `ID`s after removing `370` exact duplicate rows per table (`0` conflicting IDs, `0` unmatched IDs).
- **Group-Aware Split (`490` unique feature patterns):** `2,957` train rows (`392` groups: `221` `n`, `2,736` `y`) | `743` test rows (`98` groups: `55` `n`, `688` `y`) | **`0` group overlap**.

#### 5-Fold Group-Aware Cross-Validation (on Training Split)

| Model | CV ROC-AUC | CV PR-AUC | CV F1 (`y`) | CV Minority F1 (`n`) | CV Minority Recall (`n`) | CV Macro-F1 |
|---|---:|---:|---:|---:|---:|---:|
| **RandomForest (Selected)** | **0.9167** | 0.9913 | 0.9366 | 0.5425 | 0.8190 | 0.7395 |
| LogisticRegression | 0.9156 | 0.9921 | 0.9200 | 0.5002 | 0.8280 | 0.7101 |
| HistGradientBoosting | 0.9107 | 0.9906 | 0.8985 | 0.4392 | 0.8238 | 0.6689 |

#### Final Evaluation on Untouched Group-Aware Held-Out Test Set (`RandomForest`, `n = 743`)
- **ROC-AUC:** `0.9438` | **PR-AUC:** `0.9952` | **Accuracy:** `0.9273` | **Macro-F1:** `0.8021`
- **Majority Class (`y`, support 688):** Precision `0.9907` | Recall `0.9302` | F1 `0.9595`
- **Minority Class (`n`, support 55):** Precision `0.5052` | Recall `0.8909` | F1 `0.6447`
- **Confusion Matrix (`[[TN_n, FP_n], [FN_y, TP_y]]`):** `[[49, 6], [48, 640]]`

### Module 03 — Semantic Part Similarity (`module_03_semantic_part_similarity/results/`)
- **Dataset (`Parts.csv`):** `998` parts, `32` columns.
- **Usable Descriptions:** `663` non-empty (`335` empty / `33.57%` excluded as `NO_DESCRIPTION`); `81` exact duplicate descriptions.
- **Output (`alternatives.csv`):** `3,650` rows (`663 × 5` top-5 recommendations + `335` `NO_DESCRIPTION` rows).
- **Quality Review (`similarity_quality_review.md`):** Across 15 sampled parts, `all-MiniLM-L6-v2` reliably groups by package/footprint and voltage (`5x20mm`, `Melf`, `0603`, `1206`, `2410`) and scores exact duplicates at `1.0000`, but also scores different current ratings (e.g. `1.6A` vs `8A`) above `0.97`.

### Module 01 — Hardware / GPU Observation
- `nvidia-smi` confirmed **NVIDIA GeForce RTX 4060 Laptop GPU** (`8,188 MiB` VRAM, `1,008 MiB` used at idle).
- Live `ollama ps` / `ollama run` GPU offload was not verified in this automated run because the Ollama server was not active; verify interactively with `ollama ps` during live Streamlit inference.

---

## G. Challenges and Learnings

1. **Exact Duplicate IDs in Task 2:** Both tables contained `370` exact duplicate rows. Merging before deduplicating caused a Cartesian expansion to `4,475` rows and train/test leakage. Resolved via conflicting-ID checks, deduplication, and `validate="one_to_one"`.
2. **Repeated Feature Combinations Across Distinct IDs:** Random `80:20` splitting placed `685 / 740` (`92.6%`) test rows with exact feature-vector matches in training, inflating `RandomForest` ROC-AUC to `1.0000`. Switching both split and CV to `StratifiedGroupKFold` eliminated group overlap and yielded a realistic `0.9438` test ROC-AUC.
3. **Class Imbalance (`12.3:1`):** Accuracy alone (`92.7%`) hides minority-class behavior; reporting minority precision/recall/F1 and Macro-F1 alongside ROC-AUC and PR-AUC exposes the false-positive trade-off (`48` majority rows flagged as `n`).
4. **Missing & Duplicate Part Descriptions:** `33.57%` of `Parts.csv` lacked `DESCRIPTION` values. Excluding empty descriptions prevented meaningless self-similarity clusters, while `match_type` tagging separated exact duplicates from semantic matches.
5. **Semantic Similarity vs. Engineering Compatibility:** Embeddings capture textual context well but do not enforce numeric spec safety, motivating the explicit compatibility disclaimer and intent-aware chatbot routing.

---

## H. Project Structure

```text
automotive_ai_ml_workbench/
├── .gitattributes
├── .gitignore
├── pytest.ini
├── README.md
├── task-description.txt
├── docs/
│   ├── Architecture.md
│   ├── Assessment_Summary.md
│   ├── Challenges_and_Findings.md
│   ├── Execution_Guide.md
│   └── Technical_Decisions.md
├── module_01_local_llm_chatbot/
│   ├── __init__.py
│   ├── app.py
│   ├── config.py
│   ├── inference.py
│   ├── README.md
│   ├── requirements.txt
│   ├── components/
│   │   ├── __init__.py
│   │   ├── chat_ui.py
│   │   └── sidebar.py
│   └── tests/
│       ├── __init__.py
│       ├── test_config.py
│       └── test_inference.py
├── module_02_binary_classification/
│   ├── __init__.py
│   ├── config.py
│   ├── data_loader.py
│   ├── evaluate.py
│   ├── main.py
│   ├── preprocessing.py
│   ├── README.md
│   ├── requirements.txt
│   ├── train.py
│   ├── data/
│   │   ├── table_1.csv
│   │   └── table_2.csv
│   ├── models/
│   │   ├── best_model.joblib
│   │   └── preprocessor.joblib
│   ├── notebooks/
│   ├── results/
│   │   ├── confusion_matrix.png
│   │   ├── cv_comparison.json
│   │   ├── evaluation_report.json
│   │   └── roc_curve.png
│   └── tests/
│       ├── __init__.py
│       ├── test_data_loader.py
│       ├── test_group_split.py
│       └── test_preprocessing.py
├── module_03_semantic_part_similarity/
│   ├── __init__.py
│   ├── chatbot_integration.py
│   ├── config.py
│   ├── data_loader.py
│   ├── embedding_engine.py
│   ├── main.py
│   ├── preprocessing.py
│   ├── README.md
│   ├── requirements.txt
│   ├── similarity_engine.py
│   ├── data/
│   │   └── Parts.csv
│   ├── results/
│   │   ├── alternatives.csv
│   │   ├── eda_summary.json
│   │   └── similarity_quality_review.md
│   └── tests/
│       ├── __init__.py
│       ├── test_chatbot_integration.py
│       ├── test_parts_preprocessing.py
│       └── test_similarity.py
├── module_04_time_difference/
│   ├── __init__.py
│   ├── main.py
│   ├── README.md
│   ├── time_utils.py
│   └── tests/
│       ├── __init__.py
│       └── test_time_utils.py
└── module_05_business_hours/
    ├── __init__.py
    ├── business_hours.py
    ├── main.py
    ├── README.md
    └── tests/
        ├── __init__.py
        └── test_business_hours.py
```

---

## I. Setup and Execution Guide

### Prerequisites
- Python `3.11+`
- Ollama installed locally (for Module 01)

### 1. Environment Setup
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r module_01_local_llm_chatbot/requirements.txt
pip install -r module_02_binary_classification/requirements.txt
pip install -r module_03_semantic_part_similarity/requirements.txt
pip install pytest
```

### 2. Start Local LLM Service & Run Chatbot (Module 01)
```powershell
# Start the Ollama desktop app (or run `ollama serve` in a separate terminal)
ollama pull mistral:latest
streamlit run module_01_local_llm_chatbot/app.py
```

### 3. Run Standalone Modules (Modules 02–05)
```powershell
python module_02_binary_classification/main.py
python module_03_semantic_part_similarity/main.py
python module_04_time_difference/main.py "2022/02/15 00:05" "2022/02/15 01:00"
python module_05_business_hours/main.py "2022/02/18 16:00" "2022/02/21 10:00"
```

### 4. Create Submission ZIP (Clean Packaging, Excluding `.git` and Caches)
```powershell
$stage = Join-Path $env:TEMP "automotive_ai_ml_workbench"
if (Test-Path $stage) { Remove-Item $stage -Recurse -Force }
New-Item -ItemType Directory -Path $stage | Out-Null

$items = @(
  "README.md", "pytest.ini", ".gitignore", ".gitattributes",
  "task-description.txt", "docs",
  "module_01_local_llm_chatbot", "module_02_binary_classification",
  "module_03_semantic_part_similarity", "module_04_time_difference", "module_05_business_hours"
)
foreach ($item in $items) { Copy-Item $item -Destination $stage -Recurse -Force }
Get-ChildItem $stage -Recurse -Directory -Include "__pycache__",".pytest_cache","venv","env" | Remove-Item -Recurse -Force
Get-ChildItem $stage -Recurse -File -Include "*.pyc","*.pyo" | Remove-Item -Force

Compress-Archive -Path $stage -DestinationPath "automotive_ai_ml_workbench.zip" -Force
Remove-Item $stage -Recurse -Force
```

---

## J. Testing

Tests use `pytest` configured in `pytest.ini` (`--import-mode=importlib`, `pythonpath = .`).

```powershell
python -m pytest -v
```

- **Verified status:** **38 / 38 passed** (`10.01s`).
- **Coverage breakdown:**
  - Module 01 (`7` tests): configuration defaults, mocked Ollama health check, model parsing, streaming deltas, completion fallback, connection errors.
  - Module 02 (`7` tests): table merge integrity, conflicting duplicate-ID rejection, delimiter-safe feature grouping, zero group overlap across train/test and CV folds, leakage-free preprocessing, target encoding.
  - Module 03 (`5` tests): text cleaning (unit preservation, empty handling), no self-match, exact top-5 count, intent-aware chatbot routing and disclaimer.
  - Module 04 (`8` tests): rounding, banker's rounding, midnight/multi-day spans, reversed timestamps, invalid format validation.
  - Module 05 (`11` tests): weekday bounds, weekend exclusion, out-of-hours clamping, fractional intervals, reversed/invalid timestamp errors.

---

## K. Limitations and Future Improvements

- **Module 01:** Automated tests mock Ollama HTTP endpoints; live GPU offload (`ollama ps`) should be checked interactively. Future work could add conversation export and configurable system prompts.
- **Module 02:** Threshold tuning (currently default `0.5`) could reduce false positives on `n` depending on misclassification cost.
- **Module 03:** Dense embeddings alone do not enforce electrical/dimensional compatibility; a production version should add a second-stage structured attribute filter (current, voltage, footprint) and hybrid lexical matching for exact part codes.
- **Module 05:** Public/regional holidays are not modeled and would require a configurable holiday calendar.
