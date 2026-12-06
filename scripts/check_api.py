"""Smoke test HTTP untuk API skoring spam panggilan.

Dipakai oleh CI setelah container dinyalakan, dan bisa juga dijalankan manual:

    python scripts/check_api.py --base-url http://127.0.0.1:8000 --api-key kunci-demo

Hanya memakai pustaka standar, jadi tidak menambah dependensi.
Keluar dengan kode 1 bila ada pemeriksaan yang gagal.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]

DECISIONS = {"BLOCK", "REVIEW", "ALLOW"}
REQUEST_TIMEOUT_SEC = 15


class SmokeError(AssertionError):
    """Pemeriksaan smoke test gagal."""


def request(
    url: str,
    *,
    method: str = "GET",
    body: Optional[dict[str, Any]] = None,
    api_key: Optional[str] = None,
) -> tuple[int, dict[str, Any]]:
    """Kirim permintaan HTTP dan kembalikan (status, payload) tanpa melempar untuk 4xx/5xx."""
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["X-API-Key"] = api_key

    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = urllib.request.Request(url, data=data, headers=headers, method=method)

    try:
        with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT_SEC) as response:
            raw = response.read().decode("utf-8")
            return response.status, json.loads(raw) if raw else {}
    except urllib.error.HTTPError as error:
        raw = error.read().decode("utf-8")
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError:
            payload = {"raw": raw}
        return error.code, payload


def wait_for_health(base_url: str, wait_seconds: float) -> dict[str, Any]:
    deadline = time.monotonic() + wait_seconds
    last_error = "belum ada percobaan"
    while time.monotonic() < deadline:
        try:
            status, payload = request(f"{base_url}/health")
            if status == 200:
                return payload
            last_error = f"status {status}: {payload}"
        except (urllib.error.URLError, OSError) as error:
            last_error = str(error)
        time.sleep(2)
    raise SmokeError(f"/health tidak siap setelah {wait_seconds:.0f} detik ({last_error})")


def check_health(payload: dict[str, Any]) -> None:
    if payload.get("status") != "ok":
        raise SmokeError(f"/health status bukan ok: {payload}")
    if payload.get("model_loaded") is not True:
        raise SmokeError(f"/health melaporkan model belum dimuat: {payload}")


def check_single(base_url: str, api_key: Optional[str], sample: dict[str, Any]) -> dict[str, Any]:
    status, payload = request(f"{base_url}/score-call", method="POST", body=sample, api_key=api_key)
    if status != 200:
        raise SmokeError(f"/score-call mengembalikan {status}: {payload}")

    decision = payload.get("decision")
    if decision not in DECISIONS:
        raise SmokeError(f"decision tidak dikenal: {decision!r}")

    probability = payload.get("spam_probability")
    if not isinstance(probability, (int, float)) or not 0.0 <= float(probability) <= 1.0:
        raise SmokeError(f"spam_probability di luar rentang 0..1: {probability!r}")

    thresholds = payload.get("thresholds") or {}
    if float(thresholds.get("review", 1.0)) > float(thresholds.get("block", 0.0)):
        raise SmokeError(f"urutan threshold salah, review harus <= block: {thresholds}")

    return payload


def check_batch(base_url: str, api_key: Optional[str], batch: dict[str, Any]) -> dict[str, Any]:
    status, payload = request(f"{base_url}/score-calls", method="POST", body=batch, api_key=api_key)
    if status != 200:
        raise SmokeError(f"/score-calls mengembalikan {status}: {payload}")

    results = payload.get("results") or []
    expected = len(batch.get("calls") or [])
    if payload.get("count") != expected or len(results) != expected:
        raise SmokeError(
            f"jumlah hasil tidak cocok: count={payload.get('count')} expected={expected}"
        )

    counts = payload.get("counts") or {}
    if sum(counts.values()) != expected:
        raise SmokeError(f"ringkasan counts tidak cocok dengan jumlah record: {counts}")

    indexes = [item.get("index") for item in results]
    if indexes != list(range(expected)):
        raise SmokeError(f"index hasil tidak berurutan: {indexes}")

    return payload


def check_auth_required(base_url: str, sample: dict[str, Any]) -> None:
    status, payload = request(f"{base_url}/score-call", method="POST", body=sample)
    if status != 401:
        raise SmokeError(f"tanpa API key seharusnya 401, didapat {status}: {payload}")


def main(argv: Optional[list] = None) -> int:
    parser = argparse.ArgumentParser(description="Smoke test endpoint API skoring.")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--wait-seconds", type=float, default=90.0)
    parser.add_argument(
        "--skip-auth-check",
        action="store_true",
        help="lewati pemeriksaan 401 bila API sengaja dijalankan tanpa API key",
    )
    args = parser.parse_args(argv)

    sample = json.loads((REPO_ROOT / "examples" / "sample_call.json").read_text(encoding="utf-8"))
    batch = json.loads(
        (REPO_ROOT / "examples" / "sample_calls_batch.json").read_text(encoding="utf-8")
    )

    try:
        health = wait_for_health(args.base_url, args.wait_seconds)
        check_health(health)
        print(f"/health ok (model_created_at={health.get('model_created_at')})")

        single = check_single(args.base_url, args.api_key, sample)
        print(f"/score-call ok (decision={single['decision']}, p={single['spam_probability']})")

        batch_payload = check_batch(args.base_url, args.api_key, batch)
        print(f"/score-calls ok (count={batch_payload['count']}, counts={batch_payload['counts']})")

        if args.api_key and not args.skip_auth_check:
            check_auth_required(args.base_url, sample)
            print("/score-call tanpa API key ditolak 401")
    except SmokeError as error:
        print(f"SMOKE TEST GAGAL: {error}", file=sys.stderr)
        return 1

    print("smoke test lulus")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
