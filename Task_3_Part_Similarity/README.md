# Task 3 — Semantic Part Similarity

Finds the top-5 most similar alternative parts for every part in `Parts.csv` based on `DESCRIPTION` using local `all-MiniLM-L6-v2` sentence embeddings, and integrates into the Task 1 chatbot.

## Data Findings (`Parts.csv`)

- **Total rows:** 998 parts across 32 columns.
- **Missing descriptions:** 335 rows (~33.6%) have an empty `DESCRIPTION`; these are excluded from the similarity index and flagged as `NO_DESCRIPTION` in the output.
- **Exact duplicate descriptions:** 81 non-empty descriptions are duplicates (distinct part IDs sharing identical specifications), which naturally match each other with similarity `1.0`.
- **Technical spec density:** Descriptions mix free text with compact ratings (`5x20mm`, `250VAC`, `1.6A`), so preprocessing preserves alphanumeric tokens and units.

## Run Pipeline

```bash
python Task_3_Part_Similarity/main.py
```

Outputs:
- `Task_3_Part_Similarity/results/eda_summary.json`
- `Task_3_Part_Similarity/results/alternatives.csv`

## Tests

```bash
pytest Task_3_Part_Similarity/tests/
```

