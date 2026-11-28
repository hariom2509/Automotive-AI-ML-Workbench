"""Model training and StratifiedKFold cross-validation for Task 2."""

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline

from Task_2_Classification.config import N_SPLITS, RANDOM_SEED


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


def train_all(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    preprocessor: Any,
    n_splits: int = N_SPLITS,
) -> dict[str, dict[str, Any]]:
    """Run StratifiedKFold CV for all candidate models and refit the best pipeline."""
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_SEED)
    scoring = {
        "roc_auc": "roc_auc",
        "f1": "f1",
        "pr_auc": "average_precision",
    }

    results: dict[str, dict[str, Any]] = {}
    for name, estimator in _get_candidate_models(y_train).items():
        pipe = Pipeline(
            steps=[
                ("preprocessor", clone(preprocessor)),
                ("model", estimator),
            ]
        )
        scores = cross_validate(pipe, X_train, y_train, cv=cv, scoring=scoring, n_jobs=1)
        results[name] = {
            "pipeline": pipe,
            "cv_roc_auc": round(float(np.mean(scores["test_roc_auc"])), 4),
            "cv_f1": round(float(np.mean(scores["test_f1"])), 4),
            "cv_pr_auc": round(float(np.mean(scores["test_pr_auc"])), 4),
        }

    return results


def select_best(results: dict[str, dict[str, Any]]) -> str:
    """Select the model name with the highest mean CV ROC-AUC."""
    return max(results.keys(), key=lambda name: results[name]["cv_roc_auc"])

