# Module 03 — Semantic Part Similarity (BMW Task 3)

Finds the top-5 most similar alternative parts for every part in `Parts.csv` based on `DESCRIPTION` using local `all-MiniLM-L6-v2` sentence embeddings, and integrates into Module 01.

## Data Findings (`Parts.csv`)

- **Total rows:** 998 parts across 32 columns.
- **Missing descriptions:** 335 rows (`33.57%`) have an empty `DESCRIPTION`; excluded from the similarity index and flagged as `NO_DESCRIPTION`.
- **Exact duplicate descriptions:** 81 non-empty descriptions are duplicates across distinct part IDs, tagged as `exact_description` in `match_type`.
- **Compatibility disclaimer:** Similarity scores reflect semantic text similarity of `DESCRIPTION` only and do not guarantee electrical, mechanical, or dimensional compatibility. Verify datasheets before substitution.

## Run Pipeline

```bash
python module_03_semantic_part_similarity/main.py
```

Outputs:
- `module_03_semantic_part_similarity/results/eda_summary.json`
- `module_03_semantic_part_similarity/results/alternatives.csv`
- `module_03_semantic_part_similarity/results/similarity_quality_review.md`

## Tests

```bash
python -m pytest module_03_semantic_part_similarity/tests/ -v
```
