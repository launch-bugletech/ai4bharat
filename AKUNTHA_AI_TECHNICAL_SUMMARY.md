# Akuntha AI Technical Summary

## Architecture

```text
Open WebUI (Docker)
  ├─ STT: POST /v1/audio/transcriptions → stt_server.py
  │    ├─ Gujarati/Hindi → IndicConformer
  │    ├─ English → faster-whisper
  │    └─ Primary inference failure → Sarvam Gateway
  └─ TTS: POST /v1/audio/speech → tts_server.py
       ├─ Language routing → Edge TTS
       └─ Primary synthesis failure → Sarvam Gateway

voice_fallback.py → authenticated Sarvam Gateway (STT and TTS)
```

Project documentation describes STT on `172.17.0.1:5056` and TTS on port `5055`; TTS host binding depends on `TTS_HOST`. The Open WebUI handoff documents `host.docker.internal` URLs. These are documented settings, not a verification of the current container configuration or live connectivity.

## Relevant Files

- `stt_server.py`: OpenAI-compatible, in-memory STT HTTP handler, model lifetime, API validation, provider metrics, and Sarvam fallback routing.
- `test_stt.py`: reusable audio/model/transcription helpers and CLI; `detect_global_language()` is a general language detector.
- `test_auto_stt.py`: CLI for hybrid automatic STT routing.
- `tts_server.py`: OpenAI-compatible TTS HTTP handler, language selection, Edge TTS generation, validation logging, and Sarvam fallback routing.
- `voice_fallback.py`: gateway URL/auth handling, Sarvam request construction, response validation, timeouts, and provider counters.
- `test_voice_fallback.py`: mocked unit tests for gateway handling and STT/TTS fallback paths.
- `STT_SETUP.md`, `TTS_SETUP.md`, `TTS_OPENWEBUI_HANDOFF.md`: setup instructions and historical verification notes.

## Request Flows and Integrations

STT accepts multipart audio, decodes it in memory, then uses the existing hybrid model path. The server loads IndicConformer and cached Whisper at startup. Gujarati and Hindi are allowed through IndicConformer; English is allowed through Whisper. A primary inference exception invokes `voice_fallback.transcribe_with_gateway()` when enabled.

TTS accepts JSON at `/v1/audio/speech`. `_resolve_request_language()` scores text segments for English, Hindi, and Gujarati; unsupported confidently detected languages are rejected. `TTSHandler.do_POST()` selects an Edge voice and synthesizes audio, then invokes Sarvam only after primary synthesis failure. `voice_fallback.py` uses the configured gateway bearer key without exposing it in responses. The TTS response is MP3 with provider and detected-language headers.

## Status and Known Issues

Setup notes record prior successful STT API checks for English, Hindi, and Gujarati, and previous direct Sarvam STT/TTS checks. These are historical results, not a current end-to-end check. Mock fallback tests exist in `test_voice_fallback.py`. The latest TTS change has passed syntax validation only; runtime verification is pending.

Current reported failures are TTS HTTP 400 with `language_detection`, intermittent early stopping for Hindi/Gujarati, inconsistent Open WebUI read-aloud behavior, and repeated English TTS failures. Edge TTS and Sarvam fallback health under the latest running process have not been verified here.

## TTS Language-Failure Review

The current handler maps several distinct `ValueError` paths to the same safe log category: invalid explicit language, missing detector dependency, no supported-language evidence, or a confidently detected unsupported language (the latter is logged separately). `LangDetectException` is skipped per segment; if no segment yields supported evidence, the resolver raises “Could not establish a supported language.” `detect_global_language()` is not the main request resolver; it is used by `_choose_voice()` only when no detected language is supplied.

**Confirmed:** the current `language_detection` log category does not identify which resolver condition failed. **Not confirmed:** that an unexpected detector exception is the cause; the latest code now lets unexpected exceptions propagate. This review did not make a live request or inspect runtime logs. The category alone is insufficient to identify the exact failing branch.

## Recent Corrections and Risks

- Added `_resolve_request_language()` for supported-language and mixed-segment routing, plus categorized, privacy-safe HTTP 400 validation logs.
- Narrowed detector exception handling to `LangDetectException`; unexpected exceptions are no longer silently skipped.
- Syntax checks passed; the latest behavior has not yet been runtime-verified.
- Long or mixed responses may contain short/ambiguous segments that provide little detector evidence. Open WebUI may also send an explicit language value that the resolver rejects unless it is `en`, `hi`, or `gu`.
- Historical setup notes describe earlier host binding/connectivity; verify current process arguments and Open WebUI settings before relying on them.

## Recommended Next Action

On the host, inspect the sanitized response body for a single TTS 400 and correlate it with the existing category. Add no text logging. If it remains `language_detection`, use a controlled local request with explicit `en`, then Hindi/Gujarati samples, to isolate detector evidence versus Open WebUI fields before changing routing. Separately verify current service health and provider counters; do not infer current runtime status from syntax checks or historical notes.
