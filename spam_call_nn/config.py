"""Konfigurasi pelatihan dalam satu objek immutable."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class TrainConfig:
    seed: int = 42
    n_synthetic_samples: int = 24_000
    label_noise_rate: float = 0.04  # batas atas performa model pada data sintetis
    val_size: float = 0.15
    test_size: float = 0.15

    batch_size: int = 256
    max_epochs: int = 80
    early_stopping_patience: int = 10
    learning_rate: float = 1e-3
    l2_reg: float = 1e-4
    dropout: float = 0.30
    hidden_units: tuple[int, ...] = (64, 32)

    # Band BLOCK: memblokir panggilan sah paling mahal, jadi presisi ditekan tinggi.
    target_precision: float = 0.95
    # Band REVIEW: salah tuduh masih bisa dikoreksi lewat verifikasi, recall lebih diutamakan.
    review_precision: float = 0.70

    data_path: Path | None = None
    artifacts_dir: Path = Path("artifacts")
