"""Evaluation metrics and validation-set threshold selection."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score)


def best_f1_threshold(y: np.ndarray, score: np.ndarray) -> float:
    """Return the score threshold that maximises F1 on (y, score).

    Args:
        y: Binary labels.
        score: Predicted scores (higher = more likely positive).

    Returns:
        Threshold t; predict positive when score >= t.
    """
    y, score = np.asarray(y), np.asarray(score, dtype=float)
    if np.isnan(score).any():
        raise ValueError("scores contain NaN")
    if y.min() == y.max():
        raise ValueError("threshold selection needs both classes in y")
    p, r, t = precision_recall_curve(y, score)
    f1 = np.where(p[:-1] + r[:-1] > 0, 2 * p[:-1] * r[:-1] / np.maximum(p[:-1] + r[:-1], 1e-12), 0)
    return float(t[int(np.argmax(f1))])


def evaluate(y: np.ndarray, score: np.ndarray, threshold: float) -> dict:
    """Threshold-dependent and threshold-free metrics for one model on one dataset.

    Args:
        y: Binary labels.
        score: Predicted scores.
        threshold: Predict positive when score >= threshold.

    Returns:
        Dict with confusion matrix counts, precision, recall, F1, accuracy, PR-AUC, ROC-AUC, base rate.
    """
    y, score = np.asarray(y).astype(int), np.asarray(score, dtype=float)
    pred = (score >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    both = y.min() != y.max()
    return {
        "n": int(len(y)), "base_rate": round(float(y.mean()), 4), "threshold": float(threshold),  # exact: it is frozen and reused on test
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "precision": round(float(precision_score(y, pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y, pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y, pred, zero_division=0)), 4),
        "accuracy": round(float((pred == y).mean()), 4),
        "pr_auc": round(float(average_precision_score(y, score)), 4) if both else None,
        "roc_auc": round(float(roc_auc_score(y, score)), 4) if both else None,
    }
