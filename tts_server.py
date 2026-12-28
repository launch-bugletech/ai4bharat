"""Small OpenAI-compatible TTS endpoint for Open WebUI.

The service returns generated MP3 bytes directly; it does not create audio files.
"""

import asyncio
import json
import os
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from test_tts import detect_global_language
import voice_fallback

MAX_REQUEST_BYTES = 1_000_000
_voices: list[dict[str, Any]] | None = None
ALLOWED_LANGUAGES = frozenset({"en", "gu", "hi"})
LANGUAGE_SEGMENT_CONFIDENCE = 0.55
UNSUPPORTED_SEGMENT_CONFIDENCE = 0.75
_provider_metrics = voice_fallback.ProviderMetrics()
_tts_slot = threading.BoundedSemaphore(1)


async def _get_voices() -> list[dict[str, Any]]:
    import edge_tts

    return await edge_tts.list_voices()


async def _generate(text: str, voice_name: str) -> bytes:
    import edge_tts

    chunks = []
    async for item in edge_tts.Communicate(text, voice_name).stream():
        if item.get("type") == "audio":
            chunks.append(item["data"])
    audio = b"".join(chunks)
    if not audio:
        raise RuntimeError("The TTS provider returned no audio.")
    return audio


def _choose_voice(
    text: str,
    requested: str,
    voices: list[dict[str, Any]],
    detected_language: str | None = None,
) -> tuple[str, str]:
    lang = detected_language or detect_global_language(text)
    requested_lower = requested.strip().lower()
    if lang not in ALLOWED_LANGUAGES:
        raise ValueError(
            f"Detected language '{lang}', which is not enabled. Supported languages: en, gu, hi."
        )
    allowed_voices = [
        voice for voice in voices
        if voice.get("Locale", "").lower().split("-")[0] in ALLOWED_LANGUAGES
    ]

    # OpenAI's conventional voice names are treated as automatic voice choices.
    # The explicit Edge voice short name can be used to pin a voice when desired.
    voice_by_name = {v.get("ShortName", "").lower(): v for v in allowed_voices}
    if requested_lower in voice_by_name:
        chosen = voice_by_name[requested_lower]
        return lang, chosen["ShortName"]

    gender = "male" if requested_lower in {"male", "auto-male", "echo", "onyx"} else "female"
    matches = [
        v for v in allowed_voices
        if v.get("Locale", "").lower().split("-")[0] == lang.split("-")[0]
    ]
    if not matches:
        raise ValueError(f"Detected language '{lang}', but no matching online voice is available.")
    chosen = next((v for v in matches if v.get("Gender", "").lower() == gender), matches[0])
    return lang, chosen["ShortName"]


def _resolve_request_language(text: str, explicit_language: object = None) -> str:
    """Resolve supported languages across response segments without defaulting to English."""
    explicit = None
    if explicit_language is not None:
        if not isinstance(explicit_language, str):
            raise ValueError("Language must be one of: en, hi, gu.")
        explicit = explicit_language.strip().lower()
        if explicit not in ALLOWED_LANGUAGES:
            raise ValueError("Language must be one of: en, hi, gu.")

    try:
        from langdetect import DetectorFactory, detect_langs
        from langdetect.lang_detect_exception import LangDetectException
    except ImportError as exc:
        raise ValueError("Language detection is unavailable; provide language en, hi, or gu.") from exc

    DetectorFactory.seed = 0
    detection_text = text
    detection_text = re.sub(r"!?\[([^\]]*)\]\([^)]+\)", r" \1 ", detection_text)
    detection_text = re.sub(r"(?m)^\s{0,3}#{1,6}\s*|^\s*>+\s?", " ", detection_text)
    detection_text = re.sub(r"(?m)^\s*(?:[-+*]|\d+[.)])\s+", " ", detection_text)
    detection_text = re.sub(r"(?m)^\s*\|?(?:\s*:?-{3,}:?\s*\|)+\s*$", " ", detection_text)
    detection_text = re.sub(r"<[^>\n]*>|`{1,3}|[*~]+", " ", detection_text)
    detection_text = re.sub(
        r"(?<!\w)_{1,2}(?=\S)|(?<=\S)_{1,2}(?!\w)", " ", detection_text
    )
    detection_text = detection_text.replace("|", " ")
    segments = [
        segment.strip()
        for segment in re.split(r"(?<=[.!?।！？])\s+|[\r\n]+", detection_text)
        if sum(char.isalpha() for char in segment) >= 8
    ]
    if not segments:
        segments = [detection_text]

    scores = {language: 0.0 for language in ALLOWED_LANGUAGES}
    supported_evidence = False
    for segment in segments:
        letter_count = sum(char.isalpha() for char in segment)
        if letter_count < 4:
            continue
        gujarati_count = sum(
            char.isalpha() and 0x0A80 <= ord(char) <= 0x0AFF for char in segment
        )
        devanagari_count = sum(
            char.isalpha() and 0x0900 <= ord(char) <= 0x097F for char in segment
        )
        latin_text = "".join(
            char for char in segment
            if char.isalpha() and (
                0x0041 <= ord(char) <= 0x024F or 0x1E00 <= ord(char) <= 0x1EFF
            )
        )
        try:
            candidates = detect_langs(segment)
        except LangDetectException:
            candidates = []
        if candidates:
            top = candidates[0]
            if (
                top.lang not in ALLOWED_LANGUAGES
                and top.prob >= UNSUPPORTED_SEGMENT_CONFIDENCE
                and letter_count >= 20
            ):
                raise ValueError(
                    f"Detected unsupported language '{top.lang}'. Supported languages: en, hi, gu."
                )

        if gujarati_count >= 4:
            scores["gu"] += gujarati_count
            supported_evidence = True
        if devanagari_count >= 4:
            scores["hi"] += devanagari_count
            supported_evidence = True
        if len(latin_text) >= 4:
            try:
                latin_candidates = detect_langs(latin_text)
            except LangDetectException:
                latin_candidates = []
            if latin_candidates and latin_candidates[0].lang == "en":
                probability = latin_candidates[0].prob
                if probability >= LANGUAGE_SEGMENT_CONFIDENCE:
                    scores["en"] += len(latin_text) * probability
                    supported_evidence = True

    if explicit is not None:
        return explicit
    if not supported_evidence:
        raise ValueError("Could not establish a supported language. Provide language en, hi, or gu.")
    return max(scores, key=scores.get)


class TTSHandler(BaseHTTPRequestHandler):
    server_version = "AkunthaTTS/1.0"

    def setup(self) -> None:
        super().setup()
        self.connection.settimeout(15.0)

    def _json(self, status: int, body: dict[str, Any]) -> None:
        data = json.dumps(body).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        if self.path == "/health":
            self._json(200, {
                "status": "ok",
                "sarvam_fallback_enabled": voice_fallback.fallback_enabled(),
                "providers": _provider_metrics.snapshot(),
            })
            return
        if self.path == "/v1/audio/models":
            self._json(200, {"data": [{"id": "auto", "object": "model"}]})
            return
        if self.path == "/v1/audio/voices":
            self._json(200, {"voices": [
                {"voice_id": "auto-female", "name": "Auto detected language (female)"},
                {"voice_id": "auto-male", "name": "Auto detected language (male)"},
            ]})
            return
        self._json(404, {"error": {"message": "Not found"}})

    def do_POST(self) -> None:
        if self.path != "/v1/audio/speech":
            self._json(404, {"error": {"message": "Not found"}})
            return
        required_key = os.environ.get("TTS_API_KEY", "")
        if required_key and self.headers.get("Authorization") != f"Bearer {required_key}":
            self._json(401, {"error": {"message": "Invalid API key"}})
            return
        if not _tts_slot.acquire(blocking=False):
            self._json(503, {"error": {"message": "TTS capacity is busy; retry shortly."}})
            return
        try:
            if self.headers.get("Transfer-Encoding"):
                print("TTS validation_error category=request_framing")
                raise ValueError("Chunked JSON requests are not supported by this endpoint.")
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except (TypeError, ValueError):
                print("TTS validation_error category=content_length")
                raise
            if length <= 0 or length > MAX_REQUEST_BYTES:
                print("TTS validation_error category=content_length")
                raise ValueError(f"Request body must be between 1 and {MAX_REQUEST_BYTES} bytes.")
            try:
                request = json.loads(self.rfile.read(length))
            except (ValueError, json.JSONDecodeError):
                print("TTS validation_error category=json_parsing")
                raise
            if not isinstance(request, dict):
                print("TTS validation_error category=json_parsing")
                raise ValueError("Request body must be a JSON object.")
            text = str(request.get("input", "")).strip()
            if not text:
                print("TTS validation_error category=empty_input")
                raise ValueError("The 'input' field is required.")
            requested = str(request.get("voice", "auto-female"))
            try:
                detected_language = _resolve_request_language(text, request.get("language"))
            except ValueError as exc:
                error = str(exc)
                if error.startswith("Language must be one of:"):
                    category = "invalid_explicit_language"
                elif error.startswith("Language detection is unavailable"):
                    category = "detector_unavailable"
                elif error.startswith("Could not establish a supported language"):
                    category = "no_supported_language_evidence"
                elif error.startswith("Detected unsupported language "):
                    category = "unsupported_language"
                else:
                    category = "language_detection"
                print(f"TTS validation_error category={category}")
                raise

            lang = detected_language
            edge_started = time.perf_counter()
            try:
                global _voices
                edge_timeout = max(1.0, min(120.0, float(os.environ.get("EDGE_TTS_TIMEOUT_SECONDS", "45"))))
                if _voices is None:
                    _voices = asyncio.run(asyncio.wait_for(_get_voices(), timeout=edge_timeout))
                lang, voice = _choose_voice(text, requested, _voices, detected_language)
                audio = asyncio.run(asyncio.wait_for(_generate(text, voice), timeout=edge_timeout))
                _provider_metrics.record("primary", True, time.perf_counter() - edge_started)
                provider_name = "Edge TTS"
            except Exception:
                _provider_metrics.record("primary", False, time.perf_counter() - edge_started)
                print("Primary TTS failed; checking configured Sarvam fallback.")
                if not voice_fallback.fallback_enabled():
                    raise voice_fallback.GatewayFallbackError(
                        "Primary TTS failed; Sarvam fallback is disabled or has no configured gateway key."
                    ) from None
                fallback_started = time.perf_counter()
                try:
                    audio = voice_fallback.synthesize_with_gateway(text, detected_language)
                    _provider_metrics.record("sarvam_fallback", True, time.perf_counter() - fallback_started)
                    provider_name = "Sarvam AI (gateway fallback)"
                except Exception:
                    _provider_metrics.record("sarvam_fallback", False, time.perf_counter() - fallback_started)
                    print("Sarvam TTS fallback failed.")
                    raise voice_fallback.GatewayFallbackError(
                        "Primary TTS and Sarvam fallback both failed."
                    ) from None
            self.send_response(200)
            self.send_header("Content-Type", "audio/mpeg")
            self.send_header("Content-Length", str(len(audio)))
            self.send_header("X-Detected-Language", lang)
            self.send_header("X-TTS-Provider", provider_name)
            self.end_headers()
            self.wfile.write(audio)
        except (ValueError, json.JSONDecodeError) as exc:
            self._json(400, {"error": {"message": str(exc)}})
        except voice_fallback.GatewayFallbackError as exc:
            self._json(502, {"error": {"message": str(exc)}})
        except Exception as exc:
            print(f"TTS request failed: {type(exc).__name__}")
            self._json(502, {"error": {"message": "TTS generation failed."}})
        finally:
            _tts_slot.release()

    def log_message(self, fmt: str, *args: Any) -> None:
        print(f"{self.address_string()} - {fmt % args}")


def main() -> None:
    host = os.environ.get("TTS_HOST", "127.0.0.1")
    port = int(os.environ.get("TTS_PORT", "5055"))
    server = ThreadingHTTPServer((host, port), TTSHandler)
    print(f"OpenAI-compatible TTS listening on http://{host}:{port}/v1")
    server.serve_forever()


if __name__ == "__main__":
    main()
