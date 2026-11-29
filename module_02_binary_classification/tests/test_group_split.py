"""Tests for group-aware splitting and fold isolation in Module 02."""

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from module_02_binary_classification.config import (
    CATEGORICAL_COLS,
    NUMERIC_COLS,
    RANDOM_SEED,
    TABLE_1_PATH,
    TABLE_2_PATH,
    TARGET_COL,
)
from module_02_binary_classification.data_loader import load_table1, load_table2, merge_tables
from module_02_binary_classification.preprocessing import encode_target
from module_02_binary_classification.train import build_feature_groups, split_group_aware


def test_build_feature_groups_no_delimiter_collision():
    df = pd.DataFrame(
        {
            "a": ["x|y", "x", "x|y", np.nan, np.nan],
            "b": ["z", "y|z", "z", "k", "k"],
        }
    )
    groups = build_feature_groups(df)
    # Row 0 and Row 2 share identical values; Row 1 has embedded delimiter in a different column
    assert groups[0] == groups[2]
    assert groups[0] != groups[1]
    # Identical NaN rows share the same group
    assert groups[3] == groups[4]


def test_group_aware_split_has_zero_overlap_and_both_classes():
    t1 = load_table1(TABLE_1_PATH)
    t2 = load_table2(TABLE_2_PATH)
    df, _ = merge_tables(t1, t2)
    X = df[NUMERIC_COLS + CATEGORICAL_COLS]
    y = encode_target(df[TARGET_COL])

    X_train, X_test, y_train, y_test, g_train, g_test = split_group_aware(X, y)

    assert len(X_train) + len(X_test) == len(df)
    assert set(g_train).isdisjoint(set(g_test))
    assert set(np.unique(y_train)) == {0, 1}
    assert set(np.unique(y_test)) == {0, 1}

    # Verify zero group overlap across all 5 StratifiedGroupKFold CV folds on X_train
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
    for tr_idx, val_idx in sgkf.split(X_train, y_train, g_train):
        assert set(g_train[tr_idx]).isdisjoint(set(g_train[val_idx]))
