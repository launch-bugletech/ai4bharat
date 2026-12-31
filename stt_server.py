"""OpenAI-compatible in-memory STT API for Open WebUI.

The server reuses the repository's IndicConformer + faster-whisper logic and
never writes uploaded recordings or decoded audio to disk.
"""

import argparse
import json
import os
import threading
import time
from email import policy
from email.parser import BytesParser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import torch

import test_stt
import voice_fallback

DEFAULT_HOST = "172.17.0.1"
DEFAULT_PORT = 5056
DEFAULT_WHISPER_MODEL = "small"
MAX_UPLOAD_BYTES = 25 * 1024 * 1024
MAX_AUDIO_SECONDS = 120
BODY_READ_IDLE_TIMEOUT = 10
BODY_READ_TOTAL_TIMEOUT = 60
DECODING = "rnnt"
ALLOWED_INDIC_LANGUAGES = ("gu", "hi")
ALLOWED_WHISPER_LANGUAGES = ("en",)
ALLOWED_LANGUAGES = frozenset((*ALLOWED_INDIC_LANGUAGES, *ALLOWED_WHISPER_LANGUAGES))
_inference_slot = threading.BoundedSemaphore(1)
_upload_slot = threading.BoundedSemaphore(2)
_provider_metrics = voice_fallback.ProviderMetrics()


class RequestBodyError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


def _detect_fallback_language(text: str) -> str:
    script_counts = {"gu": 0, "hi": 0, "en": 0}
    for char in text:
        codepoint = ord(char)
        if 0x0A80 <= codepoint <= 0x0AFF:
            script_counts["gu"] += 1
        elif 0x0900 <= codepoint <= 0x097F:
            script_counts["hi"] += 1
        elif char.isascii() and char.isalpha():
            script_counts["en"] += 1
    detected, count = max(script_counts.items(), key=lambda item: item[1])
    if count == 0:
        raise voice_fallback.GatewayFallbackError(
            "Sarvam fallback transcript could not be identified as English, Gujarati, or Hindi."
        )
    if detected == "en":
        try:
            from langdetect import DetectorFactory, detect

            DetectorFactory.seed = 0
            if detect(text).lower() != "en":
                raise voice_fallback.GatewayFallbackError(
                    "Sarvam fallback transcript is outside the enabled languages."
                )
        except ImportError as exc:
            raise voice_fallback.GatewayFallbackError(
                "English fallback transcript cannot be validated because langdetect is unavailable."
            ) from exc
        except voice_fallback.GatewayFallbackError:
            raise
        except Exception as exc:
            raise voice_fallback.GatewayFallbackError(
                "Sarvam fallback transcript language could not be verified."
            ) from exc
    return detected


def _load_models(whisper_model: str):
    """Load model instances once at process startup; disallow HF downloads."""
    from faster_whisper import WhisperModel

    indic = test_stt.load_local_model(
        test_stt.LOCAL_MODEL_DIR,
        rnnt_languages=ALLOWED_INDIC_LANGUAGES,
        intra_op_num_threads=1,
    )
    whisper = WhisperModel(
        whisper_model,
        device="cpu",
        compute_type="int8",
        local_files_only=True,
    )
    return indic, whisper


def _multipart_fields(content_type: str, body: bytes) -> dict[str, tuple[str, bytes, str] | str]:
    message = BytesParser(policy=policy.default).parsebytes(
        f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("ascii") + body
    )
    if not message.is_multipart():
        raise ValueError("Content-Type must be multipart/form-data with a boundary.")
    boundary = message.get_boundary()
    if not boundary or len(boundary) > 70:
        raise ValueError("Multipart boundary is missing or invalid.")
    if message.defects:
        raise ValueError("Malformed multipart body: closing boundary or headers are invalid.")

    fields: dict[str, tuple[str, bytes, str] | str] = {}
    for part_index, part in enumerate(message.iter_parts()):
        if part_index >= 100:
            raise ValueError("Multipart request contains too many fields.")
        if part.defects:
            raise ValueError("Malformed multipart field.")
        name = part.get_param("name", header="content-disposition")
        if not name:
            continue
        if name in fields:
            raise ValueError(f"Multipart field '{name}' was provided more than once.")
        payload = part.get_payload(decode=True) or b""
        filename = part.get_filename()
        if filename is not None:
            fields[name] = (filename, payload, part.get_content_type())
        else:
            charset = part.get_content_charset() or "utf-8"
            fields[name] = payload.decode(charset, errors="replace")
    return fields


class STTHandler(BaseHTTPRequestHandler):
    server_version = "AkunthaSTT/1.0"

    def setup(self) -> None:
        super().setup()
        self.connection.settimeout(BODY_READ_IDLE_TIMEOUT)

    @property
    def server_state(self):
        return self.server.state  # type: ignore[attr-defined]

    def _json(self, status: int, payload: dict[str, Any]) -> None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _authorized(self) -> bool:
        token = os.environ.get("STT_API_KEY", "")
        return not token or self.headers.get("Authorization") == f"Bearer {token}"

    def _read_exact(self, size: int, deadline: float) -> bytes:
        data = bytearray()
        while len(data) < size:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise RequestBodyError(408, "Timed out while reading request body.")
            self.connection.settimeout(min(BODY_READ_IDLE_TIMEOUT, remaining))
            try:
                chunk = self.rfile.read(min(64 * 1024, size - len(data)))
            except TimeoutError as exc:
                raise RequestBodyError(408, "Timed out while reading request body.") from exc
            if not chunk:
                raise RequestBodyError(400, "Request body ended before the declared framing completed.")
            data.extend(chunk)
        return bytes(data)

    def _readline(self, deadline: float, max_line: int) -> bytes:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise RequestBodyError(408, "Timed out while reading request body.")
        self.connection.settimeout(min(BODY_READ_IDLE_TIMEOUT, remaining))
        try:
            line = self.rfile.readline(max_line + 1)
        except TimeoutError as exc:
            raise RequestBodyError(408, "Timed out while reading request body.") from exc
        if not line:
            raise RequestBodyError(400, "Request body ended before the declared framing completed.")
        if len(line) > max_line or not line.endswith(b"\r\n"):
            raise RequestBodyError(400, "Malformed HTTP request body framing.")
        return line

    def _read_chunked_body(self) -> bytes:
        deadline = time.monotonic() + BODY_READ_TOTAL_TIMEOUT
        body = bytearray()
        while True:
            size_line = self._readline(deadline, 128)
            size_token = size_line[:-2].split(b";", 1)[0]
            if not size_token or any(byte not in b"0123456789abcdefABCDEF" for byte in size_token):
                raise RequestBodyError(400, "Malformed chunked request: invalid chunk size.")
            size = int(size_token, 16)
            if size == 0:
                trailer_bytes = 0
                while True:
                    trailer = self._readline(deadline, 4096)
                    trailer_bytes += len(trailer)
                    if trailer_bytes > 8192:
                        raise RequestBodyError(400, "Chunked request trailers are too large.")
                    if trailer == b"\r\n":
                        return bytes(body)
                    if b":" not in trailer[:-2]:
                        raise RequestBodyError(400, "Malformed chunked request trailer.")

            if size > MAX_UPLOAD_BYTES - len(body):
                raise RequestBodyError(413, "Upload exceeds the 25 MiB request-body limit.")
            body.extend(self._read_exact(size, deadline))
            if self._read_exact(2, deadline) != b"\r\n":
                raise RequestBodyError(400, "Malformed chunked request: missing chunk terminator.")

    def _read_request_body(self) -> bytes:
        transfer_values = self.headers.get_all("Transfer-Encoding", [])
        length_values = self.headers.get_all("Content-Length", [])
        if transfer_values and length_values:
            raise RequestBodyError(400, "Ambiguous request framing: send Content-Length or Transfer-Encoding, not both.")
        if len(length_values) > 1:
            raise RequestBodyError(400, "Ambiguous request framing: multiple Content-Length headers.")
        if transfer_values:
            codings = [token.strip().lower() for value in transfer_values for token in value.split(",")]
            if codings != ["chunked"]:
                raise RequestBodyError(501, "Only Transfer-Encoding: chunked is supported.")
            return self._read_chunked_body()
        if not length_values:
            raise RequestBodyError(411, "Content-Length or Transfer-Encoding: chunked is required.")
        value = length_values[0].strip()
        if not value.isdecimal():
            raise RequestBodyError(400, "Content-Length must be a non-negative decimal integer.")
        length = int(value)
        if length == 0:
            return b""
        if length > MAX_UPLOAD_BYTES:
            raise RequestBodyError(413, "Upload exceeds the 25 MiB request-body limit.")
        return self._read_exact(length, time.monotonic() + BODY_READ_TOTAL_TIMEOUT)

    def do_GET(self) -> None:
        if self.path == "/health":
            state = self.server_state
            self._json(200, {
                "status": "ok" if state.get("ready") else "loading",
                "models_loaded": bool(state.get("ready")),
                "sarvam_fallback_enabled": voice_fallback.fallback_enabled(),
                "providers": _provider_metrics.snapshot(),
            })
            return
        if self.path == "/v1/models":
            if not self._authorized():
                self._json(401, {"error": {"message": "Invalid API key"}})
                return
            self._json(200, {
                "object": "list",
                "data": [{"id": self.server_state["model_name"], "object": "model"}],
            })
            return
        self._json(404, {"error": {"message": "Not found"}})

    def do_POST(self) -> None:
        if self.path != "/v1/audio/transcriptions":
            self._json(404, {"error": {"message": "Not found"}})
            return
        if not self._authorized():
            self._json(401, {"error": {"message": "Invalid API key"}})
            return
        if not _upload_slot.acquire(blocking=False):
            self._json(503, {"error": {"message": "Upload capacity is busy; retry shortly."}})
            return
        started = time.perf_counter()
        try:
            content_type = self.headers.get("Content-Type", "")
            if not content_type.lower().startswith("multipart/form-data"):
                raise ValueError("Content-Type must be multipart/form-data.")
            body = self._read_request_body()
            if not body:
                raise ValueError("The multipart request body is empty.")
            fields = _multipart_fields(content_type, body)
            file_field = fields.get("file")
            if not isinstance(file_field, tuple):
                raise ValueError("Multipart field 'file' is required.")
            filename, audio_bytes, audio_content_type = file_field
            if not audio_bytes:
                raise ValueError("Uploaded audio file is empty.")

            wav = test_stt.load_audio_bytes(audio_bytes, filename)
            duration = wav.shape[1] / float(test_stt.TARGET_SAMPLE_RATE)
            if duration > MAX_AUDIO_SECONDS:
                self._json(413, {"error": {"message": f"Audio exceeds the {MAX_AUDIO_SECONDS}-second limit."}})
                return

            language_value = fields.get("language", "auto")
            language = language_value.strip().lower() if isinstance(language_value, str) else "auto"
            if language not in {"", "auto", *ALLOWED_LANGUAGES}:
                raise ValueError(
                    f"Language '{language}' is not enabled. Supported languages: en, gu, hi."
                )
            prompt_value = fields.get("prompt")
            prompt = prompt_value if isinstance(prompt_value, str) and prompt_value else None
            response_value = fields.get("response_format", "json")
            response_format = response_value.lower() if isinstance(response_value, str) else "json"
            if response_format not in {"json", "verbose_json"}:
                raise ValueError("response_format must be 'json' or 'verbose_json'.")

            if not _inference_slot.acquire(blocking=False):
                self._json(503, {"error": {"message": "STT is busy; retry shortly."}})
                return
            primary_started = time.perf_counter()
            try:
                indic = self.server_state["indic"]
                whisper = self.server_state["whisper"]
                if language in {"", "auto"}:
                    detected, provider, text = test_stt.run_auto_stt_loaded(
                        wav,
                        whisper,
                        indic,
                        decoding=DECODING,
                        whisper_model=self.server_state["whisper_model"],
                        indic_langs=test_stt.SUPPORTED_LANGUAGES,
                        allowed_indic_langs=ALLOWED_INDIC_LANGUAGES,
                        whisper_langs=ALLOWED_WHISPER_LANGUAGES,
                        prompt=prompt,
                    )
                elif language in test_stt.SUPPORTED_LANGUAGES:
                    with torch.inference_mode():
                        text = indic(wav, language, DECODING)
                    detected, provider = language, f"IndicConformer ({DECODING})"
                else:
                    with torch.inference_mode():
                        text = test_stt.transcribe_with_whisper(
                            wav.squeeze(0).numpy(),
                            language=language,
                            whisper_model=self.server_state["whisper_model"],
                            whisper=whisper,
                            prompt=prompt,
                        )
                    detected, provider = language, f"Whisper ({self.server_state['whisper_model']})"
                _provider_metrics.record("primary", True, time.perf_counter() - primary_started)
            except Exception:
                _provider_metrics.record("primary", False, time.perf_counter() - primary_started)
                print("Primary STT failed; checking configured Sarvam fallback.")
                if not voice_fallback.fallback_enabled():
                    raise voice_fallback.GatewayFallbackError(
                        "Primary STT failed; Sarvam fallback is disabled or has no configured gateway key."
                    ) from None
                fallback_started = time.perf_counter()
                try:
                    sarvam_result = voice_fallback.transcribe_with_gateway(
                        audio_bytes, filename, audio_content_type
                    )
                    text = sarvam_result["text"]
                    detected = language if language in ALLOWED_LANGUAGES else _detect_fallback_language(text)
                    provider = "Sarvam AI (gateway fallback)"
                    _provider_metrics.record("sarvam_fallback", True, time.perf_counter() - fallback_started)
                except Exception:
                    _provider_metrics.record("sarvam_fallback", False, time.perf_counter() - fallback_started)
                    print("Sarvam STT fallback failed.")
                    raise voice_fallback.GatewayFallbackError(
                        "Primary STT and Sarvam fallback both failed."
                    ) from None
            finally:
                _inference_slot.release()

            elapsed = time.perf_counter() - started
            result: dict[str, Any] = {"text": text}
            if response_format == "verbose_json":
                result.update({
                    "language": detected,
                    "provider": provider,
                    "duration": round(duration, 3),
                    "processing_duration": round(elapsed, 3),
                })
            self._json(200, result)
        except RequestBodyError as exc:
            self._json(exc.status, {"error": {"message": str(exc)}})
        except voice_fallback.GatewayFallbackError as exc:
            self._json(502, {"error": {"message": str(exc)}})
        except (ValueError, UnicodeError) as exc:
            self._json(400, {"error": {"message": str(exc)}})
        except TimeoutError:
            self._json(408, {"error": {"message": "Timed out while reading request body."}})
        except Exception as exc:
            print(f"STT request failed: {type(exc).__name__}: {exc}")
            self._json(500, {"error": {"message": "Transcription failed. Check server logs."}})
        finally:
            _upload_slot.release()

    def log_message(self, fmt: str, *args: Any) -> None:
        print(f"{self.address_string()} - {fmt % args}")


class STTHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 16

    def __init__(self, address, handler, state):
        super().__init__(address, handler)
        self.state = state


def main() -> None:
    parser = argparse.ArgumentParser(description="OpenAI-compatible IndicConformer + Whisper STT API")
    parser.add_argument("--host", default=os.environ.get("STT_HOST", DEFAULT_HOST))
    parser.add_argument("--port", type=int, default=int(os.environ.get("STT_PORT", DEFAULT_PORT)))
    parser.add_argument("--whisper-model", default=os.environ.get("STT_WHISPER_MODEL", DEFAULT_WHISPER_MODEL))
    args = parser.parse_args()

    state: dict[str, Any] = {
        "ready": False,
        "model_name": "indicconformer-whisper-hybrid",
        "whisper_model": args.whisper_model,
    }
    server = STTHTTPServer((args.host, args.port), STTHandler, state)
    print(f"Loading IndicConformer and cached Whisper '{args.whisper_model}' models...")
    try:
        state["indic"], state["whisper"] = _load_models(args.whisper_model)
    except Exception:
        server.server_close()
        raise
    state["ready"] = True
    print(f"STT API ready at http://{args.host}:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("Stopping STT server...")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
