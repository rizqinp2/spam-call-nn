"""Pemilihan threshold dan ringkasan metrik evaluasi."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)

from .decision import ThresholdPolicy


@dataclass(frozen=True)
class ThresholdChoice:
    threshold: float
    precision: float
    recall: float
    meets_target: bool


def pick_threshold(
    y_true: np.ndarray, y_prob: np.ndarray, target_precision: float = 0.95
) -> ThresholdChoice:
    """Threshold terendah yang masih memenuhi target presisi (= recall maksimum)."""
    precision, recall, thresholds = precision_recall_curve(np.asarray(y_true), np.asarray(y_prob))
    precision, recall = precision[:-1], recall[:-1]

    if not thresholds.size:
        return ThresholdChoice(threshold=0.5, precision=0.0, recall=0.0, meets_target=False)

    eligible = np.flatnonzero(precision >= target_precision)
    if eligible.size:
        index = int(eligible[np.argmin(thresholds[eligible])])
        return ThresholdChoice(
            threshold=float(thresholds[index]),
            precision=float(precision[index]),
            recall=float(recall[index]),
            meets_target=True,
        )

    index = int(np.argmax(precision))
    return ThresholdChoice(
        threshold=float(thresholds[index]),
        precision=float(precision[index]),
        recall=float(recall[index]),
        meets_target=False,
    )


def pick_threshold_policy(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    block_precision: float = 0.95,
    review_precision: float = 0.70,
) -> tuple:
    """Turunkan batas BLOCK dan REVIEW dari kurva presisi-recall pada set validasi.

    BLOCK memakai target presisi tinggi karena memblokir panggilan sah paling mahal.
    REVIEW memakai presisi lebih rendah: salah tuduh di sini masih bisa dikoreksi
    oleh langkah verifikasi, sehingga recall lebih diutamakan.
    """
    block = pick_threshold(y_true, y_prob, block_precision)
    review = pick_threshold(y_true, y_prob, review_precision)
    policy = ThresholdPolicy(block=block.threshold, review=min(review.threshold, block.threshold))
    return policy, block, review


def summarize(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> dict:
    labels = np.asarray(y_true).astype(int)
    predictions = (np.asarray(y_prob) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(labels, predictions, labels=[0, 1]).ravel()

    return {
        "n_samples": int(labels.size),
        "roc_auc": round(float(roc_auc_score(labels, y_prob)), 4),
        "pr_auc": round(float(average_precision_score(labels, y_prob)), 4),
        "precision": round(float(precision_score(labels, predictions, zero_division=0)), 4),
        "recall": round(float(recall_score(labels, predictions, zero_division=0)), 4),
        "f1": round(float(f1_score(labels, predictions, zero_division=0)), 4),
        "accuracy": round(float(accuracy_score(labels, predictions)), 4),
        "true_negative": int(tn),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "true_positive": int(tp),
    }
