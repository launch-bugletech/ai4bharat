"""Shared, bounded client and counters for the existing local Sarvam gateway."""

from __future__ import annotations

import json
import os
import threading
import time
import urllib.error
import urllib.request
import uuid
from typing import Any

DEFAULT_GATEWAY_URL = "http://127.0.0.1:8091"
MAX_GATEWAY_AUDIO_BYTES = 20 * 1024 * 1024
MAX_GATEWAY_RESPONSE_BYTES = 20 * 1024 * 1024


class GatewayFallbackError(RuntimeError):
    """A safe-to-report gateway failure without response bodies or credentials."""


class ProviderMetrics:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._stats = {
            provider: {"requests": 0, "successes": 0, "failures": 0, "latency_ms_total": 0.0}
            for provider in ("primary", "sarvam_fallback")
        }

    def record(self, provider: str, success: bool, elapsed_seconds: float) -> None:
        with self._lock:
            row = self._stats[provider]
            row["requests"] += 1
            row["successes" if success else "failures"] += 1
            row["latency_ms_total"] += max(0.0, elapsed_seconds) * 1000.0

    def snapshot(self) -> dict[str, dict[str, int | float]]:
        with self._lock:
            result: dict[str, dict[str, int | float]] = {}
            for name, row in self._stats.items():
                requests = int(row["requests"])
                result[name] = {
                    **row,
                    "latency_ms_avg": round(float(row["latency_ms_total"]) / requests, 1) if requests else 0.0,
                }
            return result


def gateway_key() -> str | None:
    return os.environ.get("SARVAM_GATEWAY_API_KEY") or os.environ.get("GATEWAY_API_KEY") or None


def fallback_enabled() -> bool:
    enabled = os.environ.get("SARVAM_FALLBACK_ENABLED", "true").strip().lower()
    return enabled not in {"0", "false", "no", "off"} and gateway_key() is not None


def _gateway_url(path: str) -> str:
    base = os.environ.get("SARVAM_GATEWAY_URL", DEFAULT_GATEWAY_URL).rstrip("/")
    return f"{base}{path}"


def _timeout(kind: str, default: float) -> float:
    name = f"SARVAM_{kind.upper()}_FALLBACK_TIMEOUT_SECONDS"
    try:
        return max(1.0, min(180.0, float(os.environ.get(name, str(default)))))
    except ValueError:
        return default


def _authorized_request(url: str, data: bytes, content_type: str, timeout: float):
    token = gateway_key()
    if not token:
        raise GatewayFallbackError("Sarvam fallback is not configured with the existing gateway bearer key.")
    request = urllib.request.Request(
        url,
        data=data,
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": content_type,
            "Accept": "application/json, audio/mpeg",
        },
        method="POST",
    )
    try:
        response = urllib.request.urlopen(request, timeout=timeout)
    except urllib.error.HTTPError as exc:
        raise GatewayFallbackError(f"Sarvam gateway returned HTTP {exc.code}.") from None
    except (urllib.error.URLError, TimeoutError, OSError):
        raise GatewayFallbackError("Sarvam gateway is unreachable or timed out.") from None
    return response


def transcribe_with_gateway(audio: bytes, filename: str, content_type: str) -> dict[str, Any]:
    if len(audio) > MAX_GATEWAY_AUDIO_BYTES:
        raise GatewayFallbackError("Audio exceeds the Sarvam gateway's 20 MiB limit.")
    boundary = f"AkunthaFallback{uuid.uuid4().hex}"
    safe_name = filename.rsplit("/", 1)[-1].replace('"', "") or "audio.bin"
    body = bytearray()
    for name, value in (("model", "saaras:v4"),):
        body.extend(f"--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{value}\r\n".encode())
    body.extend(
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{safe_name}\"\r\n"
        f"Content-Type: {content_type or 'application/octet-stream'}\r\n\r\n".encode()
    )
    body.extend(audio)
    body.extend(f"\r\n--{boundary}--\r\n".encode())
    response = _authorized_request(
        _gateway_url("/v1/audio/transcriptions"),
        bytes(body),
        f"multipart/form-data; boundary={boundary}",
        _timeout("stt", 100.0),
    )
    with response:
        payload = response.read(1024 * 1024 + 1)
    if len(payload) > 1024 * 1024:
        raise GatewayFallbackError("Sarvam gateway returned an oversized transcription response.")
    try:
        result = json.loads(payload)
    except (UnicodeError, json.JSONDecodeError):
        raise GatewayFallbackError("Sarvam gateway returned invalid transcription JSON.") from None
    if not isinstance(result, dict) or not isinstance(result.get("text"), str):
        raise GatewayFallbackError("Sarvam gateway returned no transcription text.")
    if not result["text"].strip():
        raise GatewayFallbackError("Sarvam gateway returned an empty transcription.")
    return result


def synthesize_with_gateway(text: str, language: str) -> bytes:
    language_code = {"gu": "gu-IN", "hi": "hi-IN", "en": "en-IN"}.get(language)
    if language_code is None:
        raise GatewayFallbackError("Sarvam fallback does not support the detected language.")
    payload = json.dumps({
        "model": "bulbul:v4-flash",
        "input": text,
        "voice": language_code,
        "speed": 1.0,
    }, ensure_ascii=False).encode("utf-8")
    response = _authorized_request(
        _gateway_url("/v1/audio/speech"),
        payload,
        "application/json",
        _timeout("tts", 135.0),
    )
    with response:
        audio = response.read(MAX_GATEWAY_RESPONSE_BYTES + 1)
    if not audio or len(audio) > MAX_GATEWAY_RESPONSE_BYTES:
        raise GatewayFallbackError("Sarvam gateway returned empty or oversized audio.")
    return audio
