"""Evaluation metrics and diagnostic plots for Task 2."""

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def full_report(
    model: Any,
    X_test: Any,
    y_test: np.ndarray,
    model_name: str,
    results_dir: Path,
) -> dict[str, Any]:
    """Compute test metrics, print report, and save JSON + PNG artifacts."""
    results_dir.mkdir(parents=True, exist_ok=True)

    y_pred = model.predict(X_test)
    if hasattr(model, "predict_proba"):
        y_prob = model.predict_proba(X_test)[:, 1]
    else:
        y_prob = model.decision_function(X_test)

    cm = confusion_matrix(y_test, y_pred)
    metrics = {
        "model_name": model_name,
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "precision_majority_y": round(float(precision_score(y_test, y_pred, pos_label=1, zero_division=0)), 4),
        "recall_majority_y": round(float(recall_score(y_test, y_pred, pos_label=1, zero_division=0)), 4),
        "f1_majority_y": round(float(f1_score(y_test, y_pred, pos_label=1, zero_division=0)), 4),
        "precision_minority_n": round(float(precision_score(y_test, y_pred, pos_label=0, zero_division=0)), 4),
        "recall_minority_n": round(float(recall_score(y_test, y_pred, pos_label=0, zero_division=0)), 4),
        "f1_minority_n": round(float(f1_score(y_test, y_pred, pos_label=0, zero_division=0)), 4),
        "macro_f1": round(float(f1_score(y_test, y_pred, average="macro", zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_test, y_prob)), 4),
        "confusion_matrix": cm.tolist(),
    }

    print(f"\n=== Test Evaluation ({model_name}) ===")
    print(classification_report(y_test, y_pred, target_names=["n (0)", "y (1)"]))
    print("Confusion Matrix:\n", cm)

    report_path = results_dir / "evaluation_report.json"
    report_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    # Confusion matrix plot
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["n", "y"], yticklabels=["n", "y"], ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"Confusion Matrix — {model_name}")
    fig.tight_layout()
    fig.savefig(results_dir / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    # ROC curve plot
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(fpr, tpr, label=f"{model_name} (AUC = {metrics['roc_auc']:.4f})")
    ax.plot([0, 1], [0, 1], "k--", label="Random")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(f"ROC Curve — {model_name}")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(results_dir / "roc_curve.png", dpi=150)
    plt.close(fig)

    return metrics

