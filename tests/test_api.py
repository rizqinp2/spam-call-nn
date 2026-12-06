import numpy as np
import pytest
from fastapi.testclient import TestClient
from spam_call_nn.api import MAX_BATCH_SIZE, create_app
from spam_call_nn.decision import ThresholdPolicy
from spam_call_nn.schema import FEATURE_ORDER
from spam_call_nn.security import ApiKeyStore, SlidingWindowRateLimiter

PAYLOAD = {
    "call_duration_sec": 7,
    "calls_last_7d": 11,
    "calls_last_30d": 34,
    "unique_contacts_last_7d": 9,
    "missed_call_ratio": 0.62,
    "hour_of_day": 21,
    "reports_last_30d": 4,
    "number_type": "voip",
    "is_first_time_caller": 1,
    "caller_id_verified": 0,
    "ivr_detected": 1,
    "sequential_number_pattern": 1,
    "sms_followup": 1,
    "answered_before": 0,
}

POLICY = ThresholdPolicy(block=0.8, review=0.3)
OPEN_KEYS = ApiKeyStore(())


class FakeService:
    """Pengganti ScoringService: memakai probabilitas tetap tanpa memuat model."""

    def __init__(self, probabilities):
        values = np.atleast_1d(np.asarray(probabilities, dtype=float))
        self.probabilities = values
        self.card = {"created_at": "2026-12-06T08:00:00+00:00"}
        self.last_frame = None
        self.score_calls = 0

    @property
    def thresholds(self) -> ThresholdPolicy:
        return POLICY

    @property
    def model_created_at(self):
        return self.card["created_at"]

    def score(self, frame):
        self.score_calls += 1
        self.last_frame = frame
        return np.resize(self.probabilities, len(frame))


def build_client(probabilities, api_keys=None, rate_limiter=None):
    service = FakeService(probabilities)
    app = create_app(
        service=service,
        api_keys=api_keys if api_keys is not None else OPEN_KEYS,
        rate_limiter=rate_limiter
        if rate_limiter is not None
        else SlidingWindowRateLimiter(10_000, 60),
    )
    return TestClient(app), service


@pytest.mark.parametrize(
    "probability,expected",
    [(0.95, "BLOCK"), (0.8, "BLOCK"), (0.5, "REVIEW"), (0.3, "REVIEW"), (0.1, "ALLOW")],
)
def test_single_decision_bands(probability, expected):
    client, _ = build_client(probability)
    with client:
        response = client.post("/score-call", json=PAYLOAD)

    assert response.status_code == 200
    body = response.json()
    assert body["decision"] == expected
    assert body["spam_probability"] == pytest.approx(probability)
    assert body["thresholds"] == {"block": 0.8, "review": 0.3}
    assert body["model_created_at"] == "2026-12-06T08:00:00+00:00"


def test_single_payload_becomes_ordered_feature_frame():
    client, service = build_client(0.5)
    with client:
        client.post("/score-call", json=PAYLOAD)

    frame = service.last_frame
    assert list(frame.columns) == list(FEATURE_ORDER)
    assert frame.iloc[0]["is_first_time_caller"] == 1
    assert frame.iloc[0]["caller_id_verified"] == 0
    assert frame.iloc[0]["number_type"] == "voip"


def test_single_rejects_unknown_number_type():
    client, _ = build_client(0.5)
    with client:
        response = client.post("/score-call", json={**PAYLOAD, "number_type": "fax"})
    assert response.status_code == 422


def test_single_rejects_missing_field():
    payload = dict(PAYLOAD)
    payload.pop("call_duration_sec")
    client, _ = build_client(0.5)
    with client:
        response = client.post("/score-call", json=payload)
    assert response.status_code == 422


def test_single_rejects_out_of_range_value():
    client, _ = build_client(0.5)
    with client:
        response = client.post("/score-call", json={**PAYLOAD, "hour_of_day": 24})
    assert response.status_code == 422


def test_batch_returns_results_and_summary_counts():
    client, _ = build_client([0.95, 0.5, 0.1])
    with client:
        response = client.post("/score-calls", json={"calls": [PAYLOAD, PAYLOAD, PAYLOAD]})

    assert response.status_code == 200
    body = response.json()
    assert body["count"] == 3
    assert body["counts"] == {"BLOCK": 1, "REVIEW": 1, "ALLOW": 1}
    assert [item["index"] for item in body["results"]] == [0, 1, 2]
    assert [item["decision"] for item in body["results"]] == ["BLOCK", "REVIEW", "ALLOW"]
    assert body["thresholds"] == {"block": 0.8, "review": 0.3}


def test_batch_scores_every_record_in_one_pass():
    client, service = build_client(0.5)
    with client:
        response = client.post("/score-calls", json={"calls": [PAYLOAD] * 12})

    assert response.status_code == 200
    assert service.score_calls == 1
    assert len(service.last_frame) == 12
    assert list(service.last_frame.columns) == list(FEATURE_ORDER)


def test_batch_rejects_empty_list():
    client, _ = build_client(0.5)
    with client:
        response = client.post("/score-calls", json={"calls": []})
    assert response.status_code == 422


def test_batch_rejects_payload_over_size_limit():
    client, _ = build_client(0.5)
    with client:
        response = client.post("/score-calls", json={"calls": [PAYLOAD] * (MAX_BATCH_SIZE + 1)})
    assert response.status_code == 422
    assert "calls" in str(response.json()["detail"])


def test_batch_rejects_invalid_item():
    client, _ = build_client(0.5)
    payload = {"calls": [PAYLOAD, {**PAYLOAD, "number_type": "fax"}]}
    with client:
        response = client.post("/score-calls", json=payload)
    assert response.status_code == 422


def test_health_reports_loaded_model():
    client, _ = build_client(0.5)
    with client:
        response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["model_loaded"] is True


def test_api_key_is_enforced_when_configured():
    client, _ = build_client(0.5, api_keys=ApiKeyStore(("kunci-uji",)))
    with client:
        missing = client.post("/score-call", json=PAYLOAD)
        wrong = client.post("/score-call", json=PAYLOAD, headers={"X-API-Key": "kunci-salah"})
        allowed = client.post("/score-call", json=PAYLOAD, headers={"X-API-Key": "kunci-uji"})

    assert missing.status_code == 401
    assert missing.headers["WWW-Authenticate"] == "X-API-Key"
    assert wrong.status_code == 401
    assert allowed.status_code == 200
    assert allowed.json()["decision"] == "REVIEW"


def test_batch_also_requires_api_key():
    client, _ = build_client([0.95], api_keys=ApiKeyStore(("kunci-uji",)))
    with client:
        response = client.post("/score-calls", json={"calls": [PAYLOAD]})
    assert response.status_code == 401


def test_health_stays_public_when_auth_enabled():
    client, _ = build_client(0.5, api_keys=ApiKeyStore(("kunci-uji",)))
    with client:
        response = client.get("/health")
    assert response.status_code == 200


def test_rate_limit_headers_are_exposed_on_success():
    client, _ = build_client(0.5, rate_limiter=SlidingWindowRateLimiter(3, 60))
    with client:
        response = client.post("/score-call", json=PAYLOAD)

    assert response.status_code == 200
    assert response.headers["X-RateLimit-Limit"] == "3"
    assert response.headers["X-RateLimit-Remaining"] == "2"


def test_rate_limit_blocks_with_retry_after():
    client, _ = build_client(0.5, rate_limiter=SlidingWindowRateLimiter(2, 60))
    with client:
        first = client.post("/score-call", json=PAYLOAD)
        second = client.post("/score-call", json=PAYLOAD)
        third = client.post("/score-call", json=PAYLOAD)

    assert first.status_code == 200
    assert second.status_code == 200
    assert third.status_code == 429
    assert third.headers["Retry-After"] == "60"
    assert "Kuota terlampaui" in third.json()["detail"]


def test_batch_consumes_quota_by_number_of_calls():
    client, _ = build_client(0.5, rate_limiter=SlidingWindowRateLimiter(5, 60))
    with client:
        first = client.post("/score-calls", json={"calls": [PAYLOAD] * 3})
        second = client.post("/score-calls", json={"calls": [PAYLOAD] * 3})

    assert first.status_code == 200
    assert first.headers["X-RateLimit-Remaining"] == "2"
    assert second.status_code == 429
