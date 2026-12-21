"""Classification metric helpers."""

from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


def compute_classification_metrics(y_true, y_pred, class_names=None) -> dict:
    """Compute accuracy, per-class report, and confusion matrix."""
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "classification_report": classification_report(
            y_true, y_pred, target_names=class_names, output_dict=True,
            zero_division=0
        ),
        "confusion_matrix": confusion_matrix(y_true, y_pred),
    }
