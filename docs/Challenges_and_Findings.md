# Challenges and Findings

## Module 03 (BMW Task 3) — `Parts.csv` Data Quality Findings
1. **335 Missing Descriptions (33.57%):** Out of 998 parts, 335 rows have an empty `DESCRIPTION`.
   - *Handling:* Excluded from the similarity index so empty strings do not match each other; logged and exported as `NO_DESCRIPTION` in `results/alternatives.csv`.
2. **81 Exact Duplicate Descriptions:** 81 non-empty descriptions appear more than once across distinct part IDs.
   - *Handling:* Kept all in the index because they represent distinct part IDs with identical specifications; tagged via `match_type` (`exact_description` vs `semantic`).
3. **Dense Technical Spec Strings & Compatibility Risk:** Descriptions mix free text with compact ratings (`5x20mm`, `250VAC`, `1.6A`). Preserving units keeps embeddings informative, but `similarity_quality_review.md` confirms that embeddings rank different current ratings (e.g. `1.6A` vs `8A`) highly, necessitating the explicit compatibility disclaimer.

## Module 02 (BMW Task 2) — `table_1.csv` & `table_2.csv` Data Quality Findings
1. **370 Exact Duplicate Rows in Each Table:** Both `table_1.csv` and `table_2.csv` contain 4,070 rows, of which 370 are exact duplicates (3,700 unique `ID`s).
   - *Handling:* Checked for conflicting duplicate IDs (raising `ValueError` if any), deduplicated on `ID`, and enforced `validate="one_to_one"` in `pd.merge()`.
2. **Repeated Feature Combinations Across Distinct IDs:** The 3,700 unique-ID records span only **490 unique feature combinations** (`92.6%` of a random 20% test split overlaps with training feature vectors).
   - *Handling:* Replaced random `train_test_split` with `StratifiedGroupKFold` (grouped by collision-free multi-column feature groups) for **both** the held-out test split (`2,957` train / `743` test, `0` group overlap) and 5-fold CV.
3. **Severe Class Imbalance in `Type`:** `y` vs `n` is ~12.3:1 imbalanced (`3,764` vs `306` in raw `table_2.csv`).
   - *Handling:* Used `class_weight="balanced"` and reported minority-class (`n`) precision, recall, F1, Macro-F1, ROC-AUC, and PR-AUC.

## Modules 04 & 05 (BMW Tasks 4 & 5) — Edge-Case Decisions
- **Task 4 Reversed Timestamps:** `calculate_hour_difference` returns the non-negative absolute rounded hour difference.
- **Task 5 Reversed Timestamps:** `calculate_business_hours` raises `ValueError` when `end < start`, while `end == start` returns `0`.
