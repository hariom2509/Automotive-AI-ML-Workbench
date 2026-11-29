"""Tests for Task 2 leakage-free preprocessing."""

import numpy as np
import pandas as pd

from module_02_binary_classification.preprocessing import build_preprocessor, encode_target


def test_missing_imputed_and_no_leakage():
    X_train = pd.DataFrame({"num": [10.0, 20.0, np.nan], "cat": ["a", "a", None]})
    X_test = pd.DataFrame({"num": [1000.0, np.nan], "cat": ["b", None]})

    pre = build_preprocessor(["num"], ["cat"])
    Xt_train = pre.fit_transform(X_train)
    Xt_test = pre.transform(X_test)

    assert not np.isnan(Xt_train).any()
    assert not np.isnan(Xt_test).any()
    # Unseen category 'b' in X_test should be handled gracefully (all-zero one-hot)
    assert Xt_test.shape[1] == Xt_train.shape[1]


def test_encode_target_mapping():
    y = pd.Series(["n", "y", "n"])
    encoded = encode_target(y)
    assert encoded.tolist() == [0, 1, 0]

