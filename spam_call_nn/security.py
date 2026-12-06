"""Autentikasi API key sederhana dan rate limit in-memory per pemanggil.

Dua komponen:
    ApiKeyStore              memvalidasi header X-API-Key secara constant-time.
    SlidingWindowRateLimiter membatasi jumlah panggilan per jendela waktu.

Rate limiter menyimpan state di memori proses, jadi cocok untuk satu instance.
Bila API dijalankan lebih dari satu worker atau instance, pindahkan hitungan ke
Redis agar kuota berlaku global.
"""

from __future__ import annotations

import hashlib
import math
import secrets
import threading
import time
from collections import deque
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Optional


def parse_api_keys(raw: Optional[str]) -> tuple[str, ...]:
    """Pisahkan daftar kunci yang dipisahkan koma; entri kosong diabaikan."""
    if not raw:
        return ()
    return tuple(item.strip() for item in raw.split(",") if item.strip())


def fingerprint(key: str) -> str:
    """Identitas pendek untuk log dan kuota; kunci asli tidak pernah ditulis."""
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:12]


class ApiKeyStore:
    """Kumpulan kunci yang sah. Kumpulan kosong berarti autentikasi nonaktif."""

    def __init__(self, keys: Iterable[str]):
        self._keys = tuple(keys)

    @property
    def enabled(self) -> bool:
        return bool(self._keys)

    def authenticate(self, provided: Optional[str]) -> Optional[str]:
        """Kembalikan identitas pemanggil, atau None bila kunci tidak sah."""
        if not self.enabled:
            return "anonymous"
        if not provided or not provided.strip():
            return None

        candidate = provided.strip().encode("utf-8")
        for key in self._keys:
            if secrets.compare_digest(key.encode("utf-8"), candidate):
                return fingerprint(key)
        return None


@dataclass(frozen=True)
class RateLimitResult:
    allowed: bool
    limit: int
    remaining: int
    reset_after_sec: float

    @property
    def retry_after_sec(self) -> int:
        """Nilai header Retry-After; minimal 1 detik agar klien tidak spin."""
        return max(1, math.ceil(self.reset_after_sec))


class SlidingWindowRateLimiter:
    """Batasi jumlah unit (panggilan diskor) per jendela waktu, terpisah per pemanggil.

    Memakai unit, bukan jumlah request, agar satu batch besar tidak lolos hanya
    karena dihitung sebagai satu permintaan.
    """

    def __init__(
        self,
        limit: int,
        window_sec: float,
        clock: Callable[[], float] = time.monotonic,
    ):
        if limit <= 0:
            raise ValueError("limit harus > 0")
        if window_sec <= 0:
            raise ValueError("window_sec harus > 0")

        self._limit = int(limit)
        self._window = float(window_sec)
        self._clock = clock
        self._events: dict[str, deque[tuple[float, int]]] = {}
        self._lock = threading.Lock()

    @property
    def limit(self) -> int:
        return self._limit

    @property
    def window_sec(self) -> float:
        return self._window

    def _prune(self, events: deque[tuple[float, int]], now: float) -> None:
        cutoff = now - self._window
        while events and events[0][0] <= cutoff:
            events.popleft()

    def consume(self, key: str, units: int = 1) -> RateLimitResult:
        units = max(1, int(units))
        now = self._clock()

        with self._lock:
            events = self._events.setdefault(key, deque())
            self._prune(events, now)
            used = sum(unit for _, unit in events)

            if used + units > self._limit:
                reset_after = self._window - (now - events[0][0]) if events else self._window
                return RateLimitResult(
                    allowed=False,
                    limit=self._limit,
                    remaining=max(self._limit - used, 0),
                    reset_after_sec=max(reset_after, 0.0),
                )

            events.append((now, units))
            oldest = events[0][0]
            return RateLimitResult(
                allowed=True,
                limit=self._limit,
                remaining=self._limit - used - units,
                reset_after_sec=max(self._window - (now - oldest), 0.0),
            )
