"""CLI entrypoint for Task 2: end-to-end binary classification pipeline."""

import json
import sys
from pathlib import Path

import joblib
from sklearn.model_selection import train_test_split

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from Task_2_Classification.config import (
    CATEGORICAL_COLS,
    ID_COL,
    MODELS_DIR,
    NUMERIC_COLS,
    RANDOM_SEED,
    RESULTS_DIR,
    TABLE_1_PATH,
    TABLE_2_PATH,
    TARGET_COL,
    TEST_SIZE,
)
from Task_2_Classification.data_loader import load_table1, load_table2, merge_tables
from Task_2_Classification.evaluate import full_report
from Task_2_Classification.preprocessing import build_preprocessor, encode_target
from Task_2_Classification.train import select_best, train_all


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    t1 = load_table1(TABLE_1_PATH)
    t2 = load_table2(TABLE_2_PATH)
    df, merge_report = merge_tables(t1, t2, on=ID_COL)
    print("Merge Report:", json.dumps(merge_report, indent=2))

    feature_cols = NUMERIC_COLS + CATEGORICAL_COLS
    X = df[feature_cols]
    y = encode_target(df[TARGET_COL])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_SEED
    )

    preprocessor = build_preprocessor(NUMERIC_COLS, CATEGORICAL_COLS)
    cv_results = train_all(X_train, y_train, preprocessor)

    cv_summary = {
        name: {k: v for k, v in vals.items() if k != "pipeline"}
        for name, vals in cv_results.items()
    }
    print("\n=== 5-Fold Stratified CV Results ===")
    print(json.dumps(cv_summary, indent=2))
    (RESULTS_DIR / "cv_comparison.json").write_text(
        json.dumps(cv_summary, indent=2), encoding="utf-8"
    )

    best_name = select_best(cv_results)
    best_pipeline = cv_results[best_name]["pipeline"]
    best_pipeline.fit(X_train, y_train)

    joblib.dump(best_pipeline, MODELS_DIR / "best_model.joblib")
    joblib.dump(best_pipeline.named_steps["preprocessor"], MODELS_DIR / "preprocessor.joblib")

    metrics = full_report(best_pipeline, X_test, y_test, best_name, RESULTS_DIR)
    print("\nSaved artifacts to:", RESULTS_DIR)
    print("Test Metrics:", json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()

