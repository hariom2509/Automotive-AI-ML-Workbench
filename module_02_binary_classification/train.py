"""Model training and group-aware StratifiedGroupKFold split/CV for Module 02."""

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, make_scorer, recall_score
from sklearn.model_selection import StratifiedGroupKFold, cross_validate
from sklearn.pipeline import Pipeline

from module_02_binary_classification.config import N_SPLITS, RANDOM_SEED


def _get_candidate_models(y_train: np.ndarray) -> dict[str, Any]:
    """Return candidate classifiers configured for class-imbalance handling."""
    models: dict[str, Any] = {
        "LogisticRegression": LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=RANDOM_SEED
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=200,
            class_weight="balanced",
            random_state=RANDOM_SEED,
            n_jobs=-1,
        ),
    }

    try:
        from xgboost import XGBClassifier

        pos = int((y_train == 1).sum())
        neg = int((y_train == 0).sum())
        scale_pos_weight = float(neg / pos) if pos > 0 else 1.0
        models["XGBoost"] = XGBClassifier(
            n_estimators=200,
            scale_pos_weight=scale_pos_weight,
            eval_metric="logloss",
            random_state=RANDOM_SEED,
        )
    except ImportError:
        models["HistGradientBoosting"] = HistGradientBoostingClassifier(
            class_weight="balanced",
            random_state=RANDOM_SEED,
        )

    return models


def build_feature_groups(X: pd.DataFrame) -> np.ndarray:
    """Assign a collision-free integer group ID to each unique feature combination.

    Uses pandas multi-column grouping (with ``dropna=False``) rather than string
    delimiter concatenation so embedded delimiters or type differences cannot collide.
    """
    return X.groupby(list(X.columns), dropna=False, sort=False).ngroup().to_numpy()


def split_group_aware(
    X: pd.DataFrame,
    y: np.ndarray,
    n_splits: int = N_SPLITS,
    random_state: int = RANDOM_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Create a group-aware held-out train/test split (~80/20 when n_splits=5).

    Ensures identical feature combinations never span both training and test sets,
    and verifies both classes are present in each split.
    """
    groups = build_feature_groups(X)
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    train_idx, test_idx = next(sgkf.split(X, y, groups))

    train_groups = groups[train_idx]
    test_groups = groups[test_idx]
    if not set(train_groups).isdisjoint(set(test_groups)):
        raise RuntimeError("Group leakage detected between train and test splits.")

    y_train, y_test = y[train_idx], y[test_idx]
    if len(np.unique(y_train)) < 2 or len(np.unique(y_test)) < 2:
        raise RuntimeError("Both classes must be represented in train and test splits.")

    return (
        X.iloc[train_idx].reset_index(drop=True),
        X.iloc[test_idx].reset_index(drop=True),
        y_train,
        y_test,
        train_groups,
        test_groups,
    )


def train_all_grouped(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    preprocessor: Any,
    groups_train: np.ndarray | None = None,
    n_splits: int = N_SPLITS,
) -> dict[str, dict[str, Any]]:
    """Run StratifiedGroupKFold CV on the training set across all candidate models."""
    groups = groups_train if groups_train is not None else build_feature_groups(X_train)
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_SEED)
    scoring = {
        "roc_auc": "roc_auc",
        "f1": "f1",
        "pr_auc": "average_precision",
        "f1_minority_n": make_scorer(f1_score, pos_label=0, zero_division=0),
        "recall_minority_n": make_scorer(recall_score, pos_label=0, zero_division=0),
        "macro_f1": "f1_macro",
    }

    results: dict[str, dict[str, Any]] = {}
    for name, estimator in _get_candidate_models(y_train).items():
        pipe = Pipeline(
            steps=[
                ("preprocessor", clone(preprocessor)),
                ("model", estimator),
            ]
        )
        scores = cross_validate(
            pipe, X_train, y_train, cv=cv, groups=groups, scoring=scoring, n_jobs=1
        )
        results[name] = {
            "pipeline": pipe,
            "cv_roc_auc": round(float(np.mean(scores["test_roc_auc"])), 4),
            "cv_f1": round(float(np.mean(scores["test_f1"])), 4),
            "cv_pr_auc": round(float(np.mean(scores["test_pr_auc"])), 4),
            "cv_f1_minority_n": round(float(np.mean(scores["test_f1_minority_n"])), 4),
            "cv_recall_minority_n": round(float(np.mean(scores["test_recall_minority_n"])), 4),
            "cv_macro_f1": round(float(np.mean(scores["test_macro_f1"])), 4),
        }

    return results


def select_best(results: dict[str, dict[str, Any]]) -> str:
    """Select the model name with the highest mean group-aware CV ROC-AUC."""
    return max(results.keys(), key=lambda name: results[name]["cv_roc_auc"])
