# Challenges and Findings

## Task 3 — `Parts.csv` Data Quality Findings
1. **335 Missing Descriptions (33.57%):** Out of 998 parts, 335 rows have an empty `DESCRIPTION`.
   - *Handling:* Excluded from the similarity index so empty strings do not match each other; logged and exported as `NO_DESCRIPTION` in `results/alternatives.csv`.
2. **81 Exact Duplicate Descriptions:** 81 non-empty descriptions appear more than once across distinct part IDs.
   - *Handling:* Kept all in the index because they represent distinct part IDs with identical specifications; matching them at cosine similarity `1.0` is expected.
3. **Dense Technical Spec Strings:** Descriptions mix free text with compact ratings (`5x20mm`, `250VAC`, `1.6A`).
   - *Handling:* Preserved all alphanumeric tokens, units, and decimal numbers during normalization.

## Task 2 — `table_1.csv` & `table_2.csv` Data Quality Findings
1. **370 Exact Duplicate Rows in Each Table:** Both `table_1.csv` and `table_2.csv` contain 4,070 rows, of which 370 are exact duplicates (3,700 unique `ID`s).
   - *Challenge:* Merging before deduplicating caused a many-to-many join expansion to 4,475 rows and would have leaked duplicate records across train/test splits.
   - *Handling:* Deduplicated both tables on `ID` prior to inner-joining, yielding 3,700 unique records with zero row loss.
2. **Severe Class Imbalance in `Type`:** `y` vs `n` is ~12.3:1 imbalanced (`3,764` vs `306` in raw `table_2.csv`).
   - *Handling:* Used stratified splitting, `StratifiedKFold`, `class_weight="balanced"`, and reported ROC-AUC, PR-AUC, F1, and the full confusion matrix rather than accuracy alone.

## Tasks 4 & 5 — Edge-Case Decisions
- **Task 4 Reversed Timestamps:** `calculate_hour_difference` returns the non-negative absolute rounded hour difference.
- **Task 5 Reversed Timestamps:** `calculate_business_hours` raises `ValueError` when `end < start` to catch inverted arguments early, while `end == start` returns `0`.
