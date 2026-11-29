"""CLI entrypoint for Module 02 (BMW Task 2): group-aware binary classification."""

import json
import sys
from pathlib import Path

import joblib

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from module_02_binary_classification.config import (
    CATEGORICAL_COLS,
    ID_COL,
    MODELS_DIR,
    NUMERIC_COLS,
    RESULTS_DIR,
    TABLE_1_PATH,
    TABLE_2_PATH,
    TARGET_COL,
)
from module_02_binary_classification.data_loader import load_table1, load_table2, merge_tables
from module_02_binary_classification.evaluate import full_report
from module_02_binary_classification.preprocessing import build_preprocessor, encode_target
from module_02_binary_classification.train import (
    build_feature_groups,
    select_best,
    split_group_aware,
    train_all_grouped,
)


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

    X_train, X_test, y_train, y_test, groups_train, groups_test = split_group_aware(X, y)

    split_summary = {
        "unique_feature_patterns_total": int(len(set(build_feature_groups(X)))),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "train_groups": int(len(set(groups_train))),
        "test_groups": int(len(set(groups_test))),
        "group_overlap_count": int(len(set(groups_train) & set(groups_test))),
        "train_class_counts": {"n_0": int((y_train == 0).sum()), "y_1": int((y_train == 1).sum())},
        "test_class_counts": {"n_0": int((y_test == 0).sum()), "y_1": int((y_test == 1).sum())},
    }
    print("Group-Aware Split Summary:", json.dumps(split_summary, indent=2))

    preprocessor = build_preprocessor(NUMERIC_COLS, CATEGORICAL_COLS)
    grouped_cv = train_all_grouped(X_train, y_train, preprocessor, groups_train=groups_train)

    cv_summary = {
        "stratified_group_kfold": {
            name: {k: v for k, v in vals.items() if k != "pipeline"}
            for name, vals in grouped_cv.items()
        },
        "split_summary": split_summary,
    }
    print("\n=== 5-Fold Group-Aware CV (on Training Split) ===")
    print(json.dumps(cv_summary, indent=2))
    (RESULTS_DIR / "cv_comparison.json").write_text(
        json.dumps(cv_summary, indent=2), encoding="utf-8"
    )

    best_name = select_best(grouped_cv)
    best_pipeline = grouped_cv[best_name]["pipeline"]
    best_pipeline.fit(X_train, y_train)

    joblib.dump(best_pipeline, MODELS_DIR / "best_model.joblib")
    joblib.dump(best_pipeline.named_steps["preprocessor"], MODELS_DIR / "preprocessor.joblib")

    metrics = full_report(best_pipeline, X_test, y_test, best_name, RESULTS_DIR)
    print("\nSaved artifacts to:", RESULTS_DIR)
    print("Group-Aware Test Metrics:", json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
