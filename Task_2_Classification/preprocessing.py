"""Leakage-free preprocessing pipeline for Task 2."""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def build_preprocessor(
    numeric_cols: list[str],
    categorical_cols: list[str],
) -> ColumnTransformer:
    """Build a ColumnTransformer with median/mode imputation, scaling, and one-hot encoding."""
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_cols),
            ("cat", categorical_transformer, categorical_cols),
        ],
        remainder="drop",
    )


def encode_target(y: pd.Series) -> np.ndarray:
    """Encode binary target ``Type`` ('n' -> 0, 'y' -> 1)."""
    mapping = {"n": 0, "y": 1}
    normalized = y.astype(str).str.strip().str.lower()
    unknown = set(normalized.unique()) - set(mapping.keys())
    if unknown:
        raise ValueError(f"Unexpected target values in 'Type': {sorted(unknown)}")
    return normalized.map(mapping).to_numpy(dtype=np.int64)

