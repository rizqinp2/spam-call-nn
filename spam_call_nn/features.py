"""Praproses fitur: scaling numerik, one-hot kategori, passthrough flag biner."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .schema import BOOLEAN_FEATURES, CATEGORICAL_FEATURES, FEATURE_ORDER, NUMERIC_FEATURES


def build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("numeric", StandardScaler(), list(NUMERIC_FEATURES)),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                list(CATEGORICAL_FEATURES),
            ),
            ("boolean", "passthrough", list(BOOLEAN_FEATURES)),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def to_matrix(preprocessor: ColumnTransformer, frame: pd.DataFrame) -> np.ndarray:
    """Hasil transformasi selalu float32 agar cocok dengan input Keras."""
    matrix = preprocessor.transform(frame[list(FEATURE_ORDER)])
    return np.asarray(matrix, dtype="float32")
