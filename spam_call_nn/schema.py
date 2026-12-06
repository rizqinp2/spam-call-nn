"""Kontrak kolom dataset. Semua modul lain bergantung pada daftar ini."""

from __future__ import annotations

TARGET = "is_spam"

NUMERIC_FEATURES: tuple[str, ...] = (
    "call_duration_sec",
    "calls_last_7d",
    "calls_last_30d",
    "unique_contacts_last_7d",
    "missed_call_ratio",
    "hour_of_day",
    "reports_last_30d",
)

CATEGORICAL_FEATURES: tuple[str, ...] = ("number_type",)

BOOLEAN_FEATURES: tuple[str, ...] = (
    "is_first_time_caller",
    "caller_id_verified",
    "ivr_detected",
    "sequential_number_pattern",
    "sms_followup",
    "answered_before",
)

FEATURE_ORDER: tuple[str, ...] = NUMERIC_FEATURES + CATEGORICAL_FEATURES + BOOLEAN_FEATURES

NUMBER_TYPES: tuple[str, ...] = ("mobile", "landline", "voip", "international", "unknown")
