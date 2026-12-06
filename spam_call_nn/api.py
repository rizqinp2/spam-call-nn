"""REST API skoring spam panggilan dengan tiga tingkat keputusan.

Endpoint:
    POST /score-call   satu panggilan
    POST /score-calls  banyak panggilan sekaligus (dibatasi jumlahnya)
    GET  /health       status model (publik, tanpa API key)

Autentikasi memakai header X-API-Key. Bila environment SPAM_CALL_API_KEYS kosong,
autentikasi nonaktif dan seluruh pemanggil dianggap "anonymous" — hanya untuk
pengembangan lokal.

Jalankan: python -m uvicorn spam_call_nn.api:app --port 8000
"""

from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, ConfigDict, Field, field_validator

from . import __version__
from .decision import Decision, ThresholdPolicy
from .schema import BOOLEAN_FEATURES, FEATURE_ORDER, NUMBER_TYPES
from .scoring import predict_proba
from .security import ApiKeyStore, SlidingWindowRateLimiter, parse_api_keys

logger = logging.getLogger(__name__)


def _env_int(name: str, default: int) -> int:
    """Baca bilangan bulat positif dari environment; jatuh ke default bila tidak valid."""
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        value = int(raw)
    except ValueError:
        return default
    return value if value > 0 else default


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        value = float(raw)
    except ValueError:
        return default
    return value if value > 0 else default


DEFAULT_ARTIFACTS_DIR = Path(os.getenv("SPAM_CALL_ARTIFACTS", "artifacts"))
MAX_BATCH_SIZE = _env_int("SPAM_CALL_MAX_BATCH_SIZE", 500)

DEFAULT_API_KEYS = ApiKeyStore(parse_api_keys(os.getenv("SPAM_CALL_API_KEYS")))
DEFAULT_RATE_LIMIT = _env_int("SPAM_CALL_RATE_LIMIT", 600)
DEFAULT_RATE_WINDOW_SEC = _env_float("SPAM_CALL_RATE_WINDOW_SEC", 60.0)
DEFAULT_RATE_LIMITER = SlidingWindowRateLimiter(DEFAULT_RATE_LIMIT, DEFAULT_RATE_WINDOW_SEC)

MAX_CALL_DURATION_SEC = 86_400
MAX_CALL_COUNT = 100_000

api_key_scheme = APIKeyHeader(
    name="X-API-Key",
    auto_error=False,
    description="Kunci API pemanggil. Aktif bila SPAM_CALL_API_KEYS diisi.",
)


@dataclass
class ScoringService:
    """Pembungkus model, preprocessor, dan model card untuk dipakai endpoint."""

    model: Any
    preprocessor: Any
    card: dict

    @classmethod
    def from_artifacts(cls, artifacts_dir: Path) -> ScoringService:
        # Impor lambat: TensorFlow baru dimuat saat model benar-benar dibutuhkan.
        from .predict import load_artifacts

        model, preprocessor, card = load_artifacts(artifacts_dir)
        return cls(model=model, preprocessor=preprocessor, card=card)

    @property
    def thresholds(self) -> ThresholdPolicy:
        return ThresholdPolicy.from_model_card(self.card)

    @property
    def model_created_at(self) -> Optional[str]:
        return self.card.get("created_at")

    def score(self, frame: pd.DataFrame) -> np.ndarray:
        """Probabilitas untuk setiap baris; satu kali forward pass untuk frame besar."""
        return np.asarray(predict_proba(self.model, self.preprocessor, frame), dtype=float)


class CallFeatures(BaseModel):
    """Fitur satu panggilan. Rentang divalidasi agar input mustahil ditolak sebagai 422."""

    model_config = ConfigDict(extra="forbid")

    call_duration_sec: float = Field(
        ge=0, le=MAX_CALL_DURATION_SEC, description="durasi panggilan (detik)"
    )
    calls_last_7d: int = Field(ge=0, le=MAX_CALL_COUNT, description="jumlah panggilan 7 hari")
    calls_last_30d: int = Field(ge=0, le=MAX_CALL_COUNT, description="jumlah panggilan 30 hari")
    unique_contacts_last_7d: int = Field(
        ge=0, le=MAX_CALL_COUNT, description="nomor tujuan berbeda dalam 7 hari"
    )
    missed_call_ratio: float = Field(ge=0, le=1, description="proporsi panggilan tidak terjawab")
    hour_of_day: int = Field(ge=0, le=23, description="jam panggilan dimulai")
    reports_last_30d: int = Field(ge=0, le=MAX_CALL_COUNT, description="laporan pengguna 30 hari")
    number_type: str = Field(description="mobile | landline | voip | international | unknown")
    is_first_time_caller: bool
    caller_id_verified: bool
    ivr_detected: bool
    sequential_number_pattern: bool
    sms_followup: bool
    answered_before: bool

    @field_validator("number_type")
    @classmethod
    def _validate_number_type(cls, value: str) -> str:
        normalized = value.strip().lower()
        if normalized not in NUMBER_TYPES:
            raise ValueError(f"number_type harus salah satu dari: {', '.join(NUMBER_TYPES)}")
        return normalized

    @classmethod
    def frame_from_records(cls, records: list[CallFeatures]) -> pd.DataFrame:
        """Gabungkan record menjadi satu frame dengan urutan kolom identik saat pelatihan."""
        if not records:
            raise ValueError("records tidak boleh kosong")
        frame = pd.DataFrame([record.model_dump() for record in records])
        for column in BOOLEAN_FEATURES:
            frame[column] = frame[column].astype(int)
        return frame[list(FEATURE_ORDER)]

    def to_frame(self) -> pd.DataFrame:
        return type(self).frame_from_records([self])


class ThresholdsOut(BaseModel):
    block: float
    review: float


class ScoreResponse(BaseModel):
    decision: Decision
    spam_probability: float
    thresholds: ThresholdsOut
    model_created_at: Optional[str] = None
    api_version: str


class ScoreBatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    calls: list[CallFeatures] = Field(
        min_length=1,
        max_length=MAX_BATCH_SIZE,
        description=f"1 sampai {MAX_BATCH_SIZE} panggilan per permintaan",
    )


class BatchItemResult(BaseModel):
    index: int
    decision: Decision
    spam_probability: float


class ScoreBatchResponse(BaseModel):
    count: int
    counts: dict[str, int]
    results: list[BatchItemResult]
    thresholds: ThresholdsOut
    model_created_at: Optional[str] = None
    api_version: str


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_created_at: Optional[str] = None
    api_version: str


def get_service(request: Request) -> ScoringService:
    service = getattr(request.app.state, "service", None)
    if service is None:
        raise HTTPException(status_code=503, detail="Model belum dimuat")
    return service


def require_api_key(
    request: Request,
    provided: Optional[str] = Depends(api_key_scheme),
) -> str:
    """Validasi header X-API-Key dan kembalikan identitas pemanggil untuk kuota."""
    store: ApiKeyStore = request.app.state.api_keys
    caller = store.authenticate(provided)
    if caller is None:
        raise HTTPException(
            status_code=401,
            detail="API key tidak sah atau header X-API-Key tidak dikirim",
            headers={"WWW-Authenticate": "X-API-Key"},
        )
    return caller


def enforce_rate_limit(request: Request, response: Response, caller: str, units: int) -> None:
    """Potong kuota pemanggil sebesar `units` (jumlah panggilan, bukan jumlah request)."""
    limiter: SlidingWindowRateLimiter = request.app.state.rate_limiter
    result = limiter.consume(caller, units=units)

    response.headers["X-RateLimit-Limit"] = str(result.limit)
    response.headers["X-RateLimit-Remaining"] = str(result.remaining)
    response.headers["X-RateLimit-Reset"] = str(result.retry_after_sec)

    if not result.allowed:
        raise HTTPException(
            status_code=429,
            detail=(
                f"Kuota terlampaui untuk pemanggil ini: batas {result.limit} panggilan "
                f"per {int(limiter.window_sec)} detik. Kurangi ukuran batch atau tunggu."
            ),
            headers={
                "Retry-After": str(result.retry_after_sec),
                "X-RateLimit-Limit": str(result.limit),
                "X-RateLimit-Remaining": "0",
                "X-RateLimit-Reset": str(result.retry_after_sec),
            },
        )


def create_app(
    service: Optional[ScoringService] = None,
    artifacts_dir: Path = DEFAULT_ARTIFACTS_DIR,
    api_keys: Optional[ApiKeyStore] = None,
    rate_limiter: Optional[SlidingWindowRateLimiter] = None,
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if not app.state.api_keys.enabled:
            logger.warning(
                "SPAM_CALL_API_KEYS kosong: autentikasi API key NONAKTIF. "
                "Hanya untuk pengembangan lokal."
            )
        if app.state.service is None:
            app.state.service = ScoringService.from_artifacts(artifacts_dir)
        yield

    app = FastAPI(
        title="Spam Call Scoring API",
        description=(
            "Klasifikasi spam panggilan dengan MLP. Keputusan tiga tingkat: "
            "BLOCK (blokir), REVIEW (verifikasi lanjutan), ALLOW (loloskan). "
            "Endpoint skoring memerlukan header X-API-Key dan dibatasi kuotanya."
        ),
        version=__version__,
        lifespan=lifespan,
    )
    app.state.service = service
    app.state.api_keys = api_keys if api_keys is not None else DEFAULT_API_KEYS
    app.state.rate_limiter = rate_limiter if rate_limiter is not None else DEFAULT_RATE_LIMITER

    def thresholds_out(policy: ThresholdPolicy) -> ThresholdsOut:
        return ThresholdsOut(block=round(policy.block, 4), review=round(policy.review, 4))

    @app.get("/health", response_model=HealthResponse, tags=["ops"])
    def health(request: Request) -> HealthResponse:
        """Publik: dipakai probe operasional, tanpa API key dan tanpa kuota."""
        loaded = getattr(request.app.state, "service", None)
        return HealthResponse(
            status="ok" if loaded is not None else "degraded",
            model_loaded=loaded is not None,
            model_created_at=loaded.model_created_at if loaded is not None else None,
            api_version=__version__,
        )

    @app.post("/score-call", response_model=ScoreResponse, tags=["scoring"])
    def score_call(
        payload: CallFeatures,
        request: Request,
        response: Response,
        caller: str = Depends(require_api_key),
        service: ScoringService = Depends(get_service),
    ) -> ScoreResponse:
        enforce_rate_limit(request, response, caller, units=1)

        probability = float(service.score(payload.to_frame())[0])
        policy = service.thresholds
        return ScoreResponse(
            decision=policy.decide(probability),
            spam_probability=round(probability, 4),
            thresholds=thresholds_out(policy),
            model_created_at=service.model_created_at,
            api_version=__version__,
        )

    @app.post(
        "/score-calls",
        response_model=ScoreBatchResponse,
        tags=["scoring"],
        summary="Skor banyak panggilan sekaligus",
        description=(
            f"Maksimal {MAX_BATCH_SIZE} panggilan per permintaan "
            "(atur lewat environment SPAM_CALL_MAX_BATCH_SIZE). Seluruh batch dijalankan "
            "dalam satu forward pass, lalu diringkas per tingkat keputusan. Kuota dipotong "
            "sebesar jumlah panggilan dalam batch."
        ),
    )
    def score_calls(
        payload: ScoreBatchRequest,
        request: Request,
        response: Response,
        caller: str = Depends(require_api_key),
        service: ScoringService = Depends(get_service),
    ) -> ScoreBatchResponse:
        enforce_rate_limit(request, response, caller, units=len(payload.calls))

        frame = CallFeatures.frame_from_records(payload.calls)
        probabilities = service.score(frame)
        policy = service.thresholds

        results = [
            BatchItemResult(
                index=index,
                decision=policy.decide(float(probability)),
                spam_probability=round(float(probability), 4),
            )
            for index, probability in enumerate(probabilities)
        ]

        return ScoreBatchResponse(
            count=len(results),
            counts=policy.counts(probabilities),
            results=results,
            thresholds=thresholds_out(policy),
            model_created_at=service.model_created_at,
            api_version=__version__,
        )

    return app


app = create_app()
