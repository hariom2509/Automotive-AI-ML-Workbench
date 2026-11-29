# Module 02 — Binary Classification (BMW Task 2)

Predicts the binary target column `Type` (`n` = 0, `y` = 1) by inner-joining `table_1.csv` and `table_2.csv` on `ID`.

## Data & Evaluation Methodology

- **Duplicate IDs & Merge Validation:** Both `table_1.csv` (4,070 rows) and `table_2.csv` (4,070 rows) contain 370 exact duplicate rows (3,700 unique `ID`s). `merge_tables()` checks for conflicting duplicate IDs, deduplicates, and enforces `validate="one_to_one"`.
- **Group-Aware Split & CV:** The 3,700 unique-ID records span only `490` unique feature combinations. Both the held-out test split (`2,957` train / `743` test, `0` group overlap) and 5-fold CV use `StratifiedGroupKFold` grouped by collision-free multi-column feature groups.
- **Leakage Prevention:** `ColumnTransformer` (median/mode imputation, `StandardScaler`, `OneHotEncoder`) is wrapped inside a scikit-learn `Pipeline` and fit strictly inside each CV fold and on `X_train` only.

## Run Pipeline

```bash
python module_02_binary_classification/main.py
```

Outputs:
- `module_02_binary_classification/results/cv_comparison.json`
- `module_02_binary_classification/results/evaluation_report.json`
- `module_02_binary_classification/results/confusion_matrix.png`
- `module_02_binary_classification/results/roc_curve.png`
- `module_02_binary_classification/models/best_model.joblib`

## Tests

```bash
python -m pytest module_02_binary_classification/tests/ -v
```
