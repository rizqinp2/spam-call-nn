"""Dataset sintetis untuk validasi pipeline + loader CSV untuk data nyata."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .config import TrainConfig
from .schema import FEATURE_ORDER, NUMBER_TYPES, TARGET


class SchemaError(ValueError):
    """CSV tidak sesuai skema yang dibutuhkan model."""


def load_csv(path: str | Path) -> pd.DataFrame:
    """Baca dataset berlabel dan validasi kolomnya."""
    frame = pd.read_csv(path)
    missing = [column for column in (*FEATURE_ORDER, TARGET) if column not in frame.columns]
    if missing:
        raise SchemaError(f"Kolom tidak ditemukan di {path}: {missing}")

    frame = frame[list(FEATURE_ORDER) + [TARGET]].copy()
    frame[TARGET] = frame[TARGET].astype(int)

    unknown_types = sorted(set(frame["number_type"]) - set(NUMBER_TYPES))
    if unknown_types:
        raise SchemaError(f"Nilai number_type tidak dikenal: {unknown_types}")
    return frame


_SPAM_TYPE_PROB = np.array([0.25, 0.10, 0.30, 0.20, 0.15])
_LEGIT_TYPE_PROB = np.array([0.62, 0.28, 0.06, 0.02, 0.02])


def generate_synthetic(n: int, seed: int = 42, label_noise: float = 0.0) -> pd.DataFrame:
    """Bangkitkan data berlabel dengan distribusi spam vs sah yang saling tumpang tindih.

    Tujuan fungsi ini adalah menguji pipeline end-to-end, bukan mengklaim
    performa deteksi di dunia nyata.
    """
    if n <= 0:
        raise ValueError("n harus > 0")

    rng = np.random.default_rng(seed)
    is_spam = rng.random(n) < 0.30

    def draw(spam: np.ndarray, legit: np.ndarray) -> np.ndarray:
        return np.where(is_spam, spam, legit)

    def bernoulli(p_spam: float, p_legit: float) -> np.ndarray:
        return draw(rng.random(n) < p_spam, rng.random(n) < p_legit)

    duration_sec = draw(rng.lognormal(3.3, 0.7, n), rng.lognormal(4.5, 0.8, n))
    calls_7d = draw(rng.poisson(6.0, n), rng.poisson(1.1, n))
    calls_30d = draw(calls_7d * rng.integers(2, 5, n), calls_7d * rng.integers(2, 6, n))
    contacts_7d = draw(rng.poisson(5.0, n), rng.poisson(1.0, n))
    missed_ratio = draw(rng.beta(2.5, 2.0, n), rng.beta(1.2, 5.0, n))
    reports_30d = draw(rng.poisson(2.4, n), rng.poisson(0.1, n))
    hour = np.clip(np.rint(draw(rng.normal(14.0, 3.5, n), rng.normal(12.0, 5.5, n))), 0, 23).astype(
        int
    )
    number_type = draw(
        rng.choice(NUMBER_TYPES, n, p=_SPAM_TYPE_PROB),
        rng.choice(NUMBER_TYPES, n, p=_LEGIT_TYPE_PROB),
    )

    frame = pd.DataFrame(
        {
            "call_duration_sec": np.round(duration_sec, 1),
            "calls_last_7d": calls_7d,
            "calls_last_30d": calls_30d,
            "unique_contacts_last_7d": contacts_7d,
            "missed_call_ratio": np.round(missed_ratio, 3),
            "hour_of_day": hour,
            "reports_last_30d": reports_30d,
            "number_type": number_type,
            "is_first_time_caller": bernoulli(0.85, 0.25).astype(int),
            "caller_id_verified": bernoulli(0.10, 0.80).astype(int),
            "ivr_detected": bernoulli(0.55, 0.05).astype(int),
            "sequential_number_pattern": bernoulli(0.35, 0.02).astype(int),
            "sms_followup": bernoulli(0.40, 0.08).astype(int),
            "answered_before": bernoulli(0.08, 0.70).astype(int),
        }
    )

    flipped = rng.random(n) < label_noise
    frame[TARGET] = np.where(flipped, ~is_spam, is_spam).astype(int)
    return frame


def split_dataset(frame: pd.DataFrame, cfg: TrainConfig) -> dict[str, pd.DataFrame]:
    """Split stratified tiga arah: train / val (tuning threshold) / test (laporan)."""
    train_val, test = train_test_split(
        frame, test_size=cfg.test_size, stratify=frame[TARGET], random_state=cfg.seed
    )
    relative_val_size = cfg.val_size / (1.0 - cfg.test_size)
    train, val = train_test_split(
        train_val,
        test_size=relative_val_size,
        stratify=train_val[TARGET],
        random_state=cfg.seed,
    )
    return {
        "train": train.reset_index(drop=True),
        "val": val.reset_index(drop=True),
        "test": test.reset_index(drop=True),
    }
