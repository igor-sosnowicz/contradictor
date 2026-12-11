"""Classification metrics for argument detection models."""

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from src.data_models.abstract.configuration import ConfigurationValue
from src.utils.logger import logger


def log_classification_metrics(
    name: str,
    y_true: np.ndarray,
    probabilities: np.ndarray,
    threshold: float,
) -> dict[str, ConfigurationValue]:
    """Calculate and log classification metrics."""
    if len(y_true) == 0:
        logger.warning(f"{name}: Cannot calculate metrics for an empty dataset.")
        return {}

    predictions = (probabilities >= threshold).astype(int)

    accuracy = accuracy_score(y_true, predictions)
    precision = precision_score(y_true, predictions, zero_division=0)
    recall = recall_score(y_true, predictions, zero_division=0)
    f1 = f1_score(y_true, predictions, zero_division=0)

    matrix = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1],
    )

    logger.info(
        f"{name} metrics | "
        f"Accuracy: {accuracy:.4f} | "
        f"Precision: {precision:.4f} | "
        f"Recall: {recall:.4f} | "
        f"F1: {f1:.4f}"
    )

    logger.info(
        f"{name} confusion matrix "
        f"(rows=true labels [0, 1], columns=predicted labels [0, 1]):\n"
        f"{matrix}"
    )

    return {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "confusion_matrix": matrix.tolist(),
    }
