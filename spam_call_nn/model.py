"""Arsitektur MLP untuk klasifikasi biner spam panggilan."""

from __future__ import annotations

import keras
import numpy as np
from keras import layers, regularizers
from sklearn.utils.class_weight import compute_class_weight

from .config import TrainConfig


def build_model(input_dim: int, cfg: TrainConfig) -> keras.Model:
    if input_dim <= 0:
        raise ValueError("input_dim harus positif")

    inputs = keras.Input(shape=(input_dim,), name="call_features")
    x = inputs
    for index, units in enumerate(cfg.hidden_units):
        x = layers.Dense(
            units,
            kernel_initializer="he_normal",
            kernel_regularizer=regularizers.l2(cfg.l2_reg),
            name=f"dense_{index}",
        )(x)
        x = layers.BatchNormalization(name=f"batch_norm_{index}")(x)
        x = layers.Activation("relu", name=f"relu_{index}")(x)
        x = layers.Dropout(cfg.dropout, name=f"dropout_{index}")(x)

    outputs = layers.Dense(1, activation="sigmoid", name="spam_probability")(x)
    model = keras.Model(inputs=inputs, outputs=outputs, name="spam_call_mlp")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=cfg.learning_rate),
        loss="binary_crossentropy",
        metrics=[
            keras.metrics.BinaryAccuracy(name="accuracy"),
            keras.metrics.AUC(name="auc"),
            keras.metrics.AUC(name="pr_auc", curve="PR"),
        ],
    )
    return model


def compute_class_weights(labels: np.ndarray) -> dict:
    """Bobot kelas agar kelas minoritas tidak diabaikan."""
    weights = compute_class_weight("balanced", classes=np.array([0, 1]), y=np.asarray(labels))
    return {0: float(weights[0]), 1: float(weights[1])}
