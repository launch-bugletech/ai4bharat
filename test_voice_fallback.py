import io
import json
import os
import unittest
from email.parser import Parser
from types import SimpleNamespace
from unittest.mock import patch

import torch

import stt_server
import tts_server
import voice_fallback


class _FakeConnection:
    def settimeout(self, _timeout):
        pass


def _handler(handler_type, path, body, content_type):
    handler = handler_type.__new__(handler_type)
    handler.path = path
    handler.headers = Parser().parsestr(
        f"Content-Type: {content_type}\nContent-Length: {len(body)}\n"
    )
    handler.rfile = io.BytesIO(body)
    handler.wfile = io.BytesIO()
    handler.connection = _FakeConnection()
    handler.server = SimpleNamespace(state={
        "ready": True,
        "indic": object(),
        "whisper": object(),
        "whisper_model": "small",
        "model_name": "indicconformer-whisper-hybrid",
    })
    handler.status = None
    handler.send_response = lambda status, *_args: setattr(handler, "status", status)
    handler.send_header = lambda *_args: None
    handler.end_headers = lambda: None
    return handler


def _stt_handler(response_format="json"):
    boundary = "test-boundary"
    body = (
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"response_format\"\r\n\r\n{response_format}\r\n"
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"sample.wav\"\r\n"
        "Content-Type: audio/wav\r\n\r\naudio bytes\r\n"
        f"--{boundary}--\r\n"
    ).encode()
    return _handler(
        stt_server.STTHandler,
        "/v1/audio/transcriptions",
        body,
        f"multipart/form-data; boundary={boundary}",
    )


class _Response(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *_args):
        self.close()


class SarvamFallbackTests(unittest.TestCase):
    def test_chunked_upload_framing_is_preserved(self):
        boundary = "chunk-boundary"
        body = (
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"x.webm\"\r\n"
            "Content-Type: audio/webm\r\n\r\n\x00binary\xff\r\n"
            f"--{boundary}--\r\n"
        ).encode("latin1")
        framed = f"{len(body):x}\r\n".encode() + body + b"\r\n0\r\n\r\n"
        handler = _handler(
            stt_server.STTHandler,
            "/v1/audio/transcriptions",
            b"",
            f"multipart/form-data; boundary={boundary}",
        )
        handler.headers = Parser().parsestr(
            f"Content-Type: multipart/form-data; boundary={boundary}\nTransfer-Encoding: chunked\n"
        )
        handler.rfile = io.BytesIO(framed)
        self.assertEqual(handler._read_request_body(), body)
        self.assertEqual(stt_server._multipart_fields(
            f"multipart/form-data; boundary={boundary}", body
        )["file"][1], b"\x00binary\xff")

    def test_gateway_clients_use_existing_bearer_contract(self):
        calls = []

        def fake_urlopen(request, timeout):
            calls.append((request.full_url, request.get_header("Authorization"), timeout))
            if request.full_url.endswith("transcriptions"):
                return _Response(b'{"text":"hello"}')
            return _Response(b"ID3mock-mp3")

        with patch.dict(os.environ, {"SARVAM_GATEWAY_API_KEY": "test-secret"}), patch(
            "voice_fallback.urllib.request.urlopen", side_effect=fake_urlopen
        ):
            stt = voice_fallback.transcribe_with_gateway(b"audio", "sample.webm", "audio/webm")
            audio = voice_fallback.synthesize_with_gateway("નમસ્તે", "gu")

        self.assertEqual(stt["text"], "hello")
        self.assertTrue(audio.startswith(b"ID3"))
        self.assertEqual([call[0].rsplit("/", 1)[-1] for call in calls], ["transcriptions", "speech"])
        self.assertTrue(all(call[1] == "Bearer test-secret" for call in calls))

    def test_stt_primary_failure_uses_sarvam_and_returns_openai_shape(self):
        handler = _stt_handler("verbose_json")
        with patch("stt_server.test_stt.load_audio_bytes", return_value=torch.zeros((1, 16000))), patch(
            "stt_server.test_stt.run_auto_stt_loaded", side_effect=RuntimeError("injected primary failure")
        ), patch("stt_server.voice_fallback.fallback_enabled", return_value=True), patch(
            "stt_server.voice_fallback.transcribe_with_gateway", return_value={"text": "નમસ્તે"}
        ) as fallback:
            handler.do_POST()

        result = json.loads(handler.wfile.getvalue())
        self.assertEqual(handler.status, 200)
        self.assertEqual(result["text"], "નમસ્તે")
        self.assertEqual(result["provider"], "Sarvam AI (gateway fallback)")
        fallback.assert_called_once()

    def test_stt_primary_success_does_not_call_sarvam(self):
        handler = _stt_handler()
        with patch("stt_server.test_stt.load_audio_bytes", return_value=torch.zeros((1, 16000))), patch(
            "stt_server.test_stt.run_auto_stt_loaded", return_value=("hi", "IndicConformer (rnnt)", "नमस्ते")
        ), patch("stt_server.voice_fallback.transcribe_with_gateway") as fallback:
            handler.do_POST()
        self.assertEqual(handler.status, 200)
        self.assertEqual(json.loads(handler.wfile.getvalue())["text"], "नमस्ते")
        fallback.assert_not_called()

    def test_tts_primary_failure_uses_sarvam_mp3_response(self):
        async def fail_edge_voices():
            raise RuntimeError("injected Edge failure")

        body = json.dumps({"model": "auto", "input": "नमस्ते", "voice": "auto-female"}).encode()
        handler = _handler(tts_server.TTSHandler, "/v1/audio/speech", body, "application/json")
        with patch("tts_server.detect_global_language", return_value="hi"), patch(
            "tts_server._get_voices", new=fail_edge_voices
        ), patch("tts_server.voice_fallback.fallback_enabled", return_value=True), patch(
            "tts_server.voice_fallback.synthesize_with_gateway", return_value=b"ID3sarvam-audio"
        ) as fallback:
            handler.do_POST()

        self.assertEqual(handler.status, 200)
        self.assertEqual(handler.wfile.getvalue(), b"ID3sarvam-audio")
        fallback.assert_called_once_with("नमस्ते", "hi")

    def test_tts_primary_success_does_not_call_sarvam(self):
        async def voices():
            return [{"Locale": "hi-IN", "Gender": "Female", "ShortName": "hi-IN-SwaraNeural"}]

        async def edge_audio(_text, _voice):
            return b"ID3edge-audio"

        body = json.dumps({"model": "auto", "input": "नमस्ते", "voice": "auto-female"}).encode()
        handler = _handler(tts_server.TTSHandler, "/v1/audio/speech", body, "application/json")
        with patch("tts_server.detect_global_language", return_value="hi"), patch(
            "tts_server._get_voices", new=voices
        ), patch("tts_server._generate", new=edge_audio), patch("tts_server._voices", None), patch(
            "tts_server.voice_fallback.synthesize_with_gateway"
        ) as fallback:
            handler.do_POST()
        self.assertEqual(handler.status, 200)
        self.assertEqual(handler.wfile.getvalue(), b"ID3edge-audio")
        fallback.assert_not_called()

    def test_tts_both_failures_return_safe_502(self):
        async def fail_edge_voices():
            raise RuntimeError("private Edge detail")

        body = json.dumps({"model": "auto", "input": "नमस्ते", "voice": "auto-female"}).encode()
        handler = _handler(tts_server.TTSHandler, "/v1/audio/speech", body, "application/json")
        with patch("tts_server.detect_global_language", return_value="hi"), patch(
            "tts_server._get_voices", new=fail_edge_voices
        ), patch("tts_server.voice_fallback.fallback_enabled", return_value=True), patch(
            "tts_server.voice_fallback.synthesize_with_gateway", side_effect=RuntimeError("private Sarvam detail")
        ):
            handler.do_POST()
        self.assertEqual(handler.status, 502)
        response = handler.wfile.getvalue().decode()
        self.assertIn("Primary TTS and Sarvam fallback both failed.", response)
        self.assertNotIn("private", response)

    def test_both_failures_return_safe_502(self):
        handler = _stt_handler()
        with patch("stt_server.test_stt.load_audio_bytes", return_value=torch.zeros((1, 16000))), patch(
            "stt_server.test_stt.run_auto_stt_loaded", side_effect=RuntimeError("private details")
        ), patch("stt_server.voice_fallback.fallback_enabled", return_value=True), patch(
            "stt_server.voice_fallback.transcribe_with_gateway", side_effect=RuntimeError("private gateway detail")
        ):
            handler.do_POST()
        self.assertEqual(handler.status, 502)
        response = handler.wfile.getvalue().decode()
        self.assertIn("Primary STT and Sarvam fallback both failed.", response)
        self.assertNotIn("private", response)


if __name__ == "__main__":
    unittest.main()
