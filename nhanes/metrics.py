"""Metrics shared by the NHANES modeling experiments."""

from sklearn.metrics import auc, precision_recall_curve


def trapezoidal_auprc(labels, scores):
    """Integrate precision over recall using the trapezoidal rule."""
    precision, recall, _ = precision_recall_curve(labels, scores)
    return auc(recall, precision)
