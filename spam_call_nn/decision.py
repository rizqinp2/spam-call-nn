"""Kebijakan tiga tingkat keputusan: BLOCK, REVIEW, ALLOW.

Satu sumber kebenaran untuk batas probabilitas, dipakai oleh pelatihan,
CLI prediksi, dan REST API.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Optional

import numpy as np


class Decision(str, Enum):
    BLOCK = "BLOCK"
    REVIEW = "REVIEW"
    ALLOW = "ALLOW"


@dataclass(frozen=True)
class ThresholdPolicy:
    """Batas bawah probabilitas untuk setiap tingkat keputusan.

    p >= block  -> BLOCK  (keyakinan tinggi, blokir)
    p >= review -> REVIEW (perlu verifikasi, mis. tantangan IVR atau tinjauan manusia)
    p <  review -> ALLOW
    """

    block: float
    review: float

    def __post_init__(self) -> None:
        if not 0.0 <= self.review <= self.block <= 1.0:
            raise ValueError(
                "threshold harus memenuhi 0 <= review <= block <= 1, "
                f"didapat block={self.block}, review={self.review}"
            )

    def decide(self, probability: float) -> Decision:
        if probability >= self.block:
            return Decision.BLOCK
        if probability >= self.review:
            return Decision.REVIEW
        return Decision.ALLOW

    def decide_many(self, probabilities) -> np.ndarray:
        values = np.asarray(probabilities, dtype=float)
        return np.where(
            values >= self.block,
            Decision.BLOCK.value,
            np.where(values >= self.review, Decision.REVIEW.value, Decision.ALLOW.value),
        )

    def counts(self, probabilities) -> dict:
        decisions = self.decide_many(probabilities)
        return {decision.value: int((decisions == decision.value).sum()) for decision in Decision}

    @classmethod
    def from_model_card(cls, card: dict) -> ThresholdPolicy:
        """Baca threshold dari model card; kartu lama hanya punya satu threshold."""
        structured = card.get("thresholds")
        if isinstance(structured, dict) and {"block", "review"} <= set(structured):
            return cls(block=float(structured["block"]), review=float(structured["review"]))

        legacy = card.get("decision_threshold")
        if legacy is None:
            raise ValueError("Model card tidak memuat 'thresholds' maupun 'decision_threshold'")
        threshold = float(legacy)
        # Kartu lama tidak punya band REVIEW, jadi band tersebut kosong.
        return cls(block=threshold, review=threshold)


def describe_card(card: dict) -> Optional[str]:
    return card.get("created_at")
