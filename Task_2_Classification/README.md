# Task 2 — Binary Classification (`Type`)

Predicts the binary target column `Type` (`n` = 0, `y` = 1) by inner-joining `table_1.csv` and `table_2.csv` on `ID`.

## Data & Imbalance Findings

- **Duplicate IDs & Merge:** Both `table_1.csv` (4,070 rows) and `table_2.csv` (4,070 rows) contain 370 exact duplicate rows (3,700 unique `ID`s). Deduplicating on `ID` before inner-joining yields 3,700 unique records with zero row loss and prevents duplicate leakage across train/test splits.
- **Class distribution:** `y` = 3,764 (92.5%), `n` = 306 (7.5%) — ~12.3:1 imbalance.
- **Leakage prevention:** `ColumnTransformer` (median/mode imputation, `StandardScaler`, `OneHotEncoder`) is wrapped inside a scikit-learn `Pipeline` and fit strictly inside each CV fold and on `X_train` only.

## Run Pipeline

```bash
python Task_2_Classification/main.py
```

Outputs:
- `Task_2_Classification/results/cv_comparison.json`
- `Task_2_Classification/results/evaluation_report.json`
- `Task_2_Classification/results/confusion_matrix.png`
- `Task_2_Classification/results/roc_curve.png`
- `Task_2_Classification/models/best_model.joblib`

## Tests

```bash
pytest Task_2_Classification/tests/
```
