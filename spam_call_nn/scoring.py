"""Fungsi inferensi yang dipakai bersama oleh pelatihan, evaluasi, dan Prediksi."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .features import to_matrix
from .schema import FEATURE_ORDER


def predict_proba(model, preprocessor, frame: pd.DataFrame) -> np.ndarray:
    """Probabilitas spam untuk setiap baris pada frame."""
    return model.predict(to_matrix(preprocessor, frame), verbose=0).ravel()


def apply_threshold(probabilities: np.ndarray, threshold: float) -> np.ndarray:
    return (np.asarray(probabilities) >= threshold).astype(int)


def permutation_importance(
    model,
    preprocessor,
    frame: pd.DataFrame,
    y_true: np.ndarray,
    n_repeats: int = 5,
    seed: int = 0,
    top_k: int = 8,
) -> list:
    """Turunnya ROC-AUC saat satu fitur diacak: indikator kontribusi fitur."""
    rng = np.random.default_rng(seed)
    labels = np.asarray(y_true)
    baseline = roc_auc_score(labels, predict_proba(model, preprocessor, frame))

    rows: list = []
    for feature in FEATURE_ORDER:
        drops = []
        for _ in range(n_repeats):
            shuffled = frame.copy()
            shuffled[feature] = rng.permutation(shuffled[feature].to_numpy())
            drops.append(
                baseline - roc_auc_score(labels, predict_proba(model, preprocessor, shuffled))
            )
        rows.append(
            {
                "feature": feature,
                "auc_drop_mean": round(float(np.mean(drops)), 4),
                "auc_drop_std": round(float(np.std(drops)), 4),
            }
        )

    rows.sort(key=lambda row: row["auc_drop_mean"], reverse=True)
    return rows[:top_k]
