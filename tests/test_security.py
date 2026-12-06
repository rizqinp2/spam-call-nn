import pytest
from spam_call_nn.security import (
    ApiKeyStore,
    SlidingWindowRateLimiter,
    fingerprint,
    parse_api_keys,
)


class Clock:
    """Jam palsu agar pengujian jendela waktu deterministik."""

    def __init__(self):
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def test_parse_api_keys_skips_blank_entries():
    assert parse_api_keys(None) == ()
    assert parse_api_keys("") == ()
    assert parse_api_keys(" a , ,b ") == ("a", "b")


def test_disabled_store_treats_everyone_as_anonymous():
    store = ApiKeyStore(())
    assert not store.enabled
    assert store.authenticate(None) == "anonymous"
    assert store.authenticate("apa pun") == "anonymous"


def test_enabled_store_accepts_only_listed_keys():
    store = ApiKeyStore(("kunci-a", "kunci-b"))
    assert store.enabled
    assert store.authenticate("kunci-a") == fingerprint("kunci-a")
    assert store.authenticate("kunci-b") == fingerprint("kunci-b")
    assert store.authenticate("kunci-c") is None
    assert store.authenticate(None) is None
    assert store.authenticate("   ") is None


def test_limiter_allows_up_to_limit_then_blocks():
    clock = Clock()
    limiter = SlidingWindowRateLimiter(limit=2, window_sec=60, clock=clock)

    first = limiter.consume("a")
    second = limiter.consume("a")
    third = limiter.consume("a")

    assert (first.allowed, first.remaining) == (True, 1)
    assert (second.allowed, second.remaining) == (True, 0)
    assert third.allowed is False
    assert third.retry_after_sec == 60


def test_limiter_charges_units_not_requests():
    clock = Clock()
    limiter = SlidingWindowRateLimiter(limit=5, window_sec=60, clock=clock)

    assert limiter.consume("a", units=3).allowed
    blocked = limiter.consume("a", units=3)
    assert blocked.allowed is False
    assert blocked.remaining == 2
    assert limiter.consume("a", units=2).allowed


def test_limiter_frees_capacity_after_window():
    clock = Clock()
    limiter = SlidingWindowRateLimiter(limit=1, window_sec=10, clock=clock)

    assert limiter.consume("a").allowed
    assert limiter.consume("a").allowed is False

    clock.now = 10.5
    assert limiter.consume("a").allowed


def test_quotas_are_independent_per_caller():
    clock = Clock()
    limiter = SlidingWindowRateLimiter(limit=1, window_sec=10, clock=clock)

    assert limiter.consume("a").allowed
    assert limiter.consume("b").allowed
    assert limiter.consume("a").allowed is False


def test_invalid_configuration_is_rejected():
    with pytest.raises(ValueError):
        SlidingWindowRateLimiter(limit=0, window_sec=60)
    with pytest.raises(ValueError):
        SlidingWindowRateLimiter(limit=10, window_sec=0)
