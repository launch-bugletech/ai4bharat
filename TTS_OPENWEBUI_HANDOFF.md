# TTS and Open WebUI handoff

This note summarizes the local Open WebUI STT and TTS adapters in `ai4bharat-models` so the project chat can continue from the current state.

## Goal

Use Open WebUI as the interface for customer audio and assistant speech. Open WebUI remains in Docker; this folder does not install or depend on Open WebUI packages. STT recordings are processed in memory. TTS audio is returned directly to Open WebUI for playback instead of being saved as an output file.

## Changes made

### `test_tts.py`

- Added automatic language identification with `langdetect` for the online path.
- Added online speech synthesis using `edge-tts` and language-matched voices.
- The default backend is online; use `--backend indic` for the existing local AI4Bharat TTS path.
- Online CLI output is MP3. The local Indic backend continues to output WAV.
- Online TTS is restricted to English (`en`), Gujarati (`gu`), and Hindi (`hi`). Urdu and other detected languages are rejected rather than voiced.
- The local `--backend indic` CLI retains its AI4Bharat checkpoint language list.

### `tts_server.py`

- Added a small standard-library HTTP server with an OpenAI-compatible `POST /v1/audio/speech` endpoint.
- The endpoint accepts JSON including `input`, `model`, `voice`, and `response_format` and returns MP3 audio bytes.
- It detects the text language and selects a matching Edge voice for `auto-female` or `auto-male`.
- It allows only English, Gujarati, and Hindi voices. Urdu and other languages return an error.
- Audio is returned in the HTTP response and is not written to a generated audio file.
- Includes `GET /health`, `GET /v1/audio/models`, and `GET /v1/audio/voices`.
- Optional bearer-token authentication is enabled when `TTS_API_KEY` is set.
- Uses `edge-tts` and `langdetect`; it does not import Open WebUI.

### `stt_server.py`

- Provides `POST /v1/audio/transcriptions`, `GET /health`, and `GET /v1/models` on port 5056.
- Reuses the hybrid IndicConformer + faster-whisper pipeline in `test_stt.py`; models are loaded once and Whisper is configured not to download weights.
- Parses multipart requests with either `Content-Length` or `Transfer-Encoding: chunked`. This fixes the HTTP 400 caused by Open WebUI streaming the upload through an async generator and omitting `Content-Length`.
- Applies a 25 MiB request limit, 120-second decoded-audio limit, body read timeouts and concurrency limits. Audio and ffmpeg decoding stay in memory/pipes.
- The Open WebUI API is restricted to Hindi and Gujarati via IndicConformer and English via Whisper. Explicit other language codes are rejected. The standalone `test_stt.py` CLI keeps its original language behavior.

### `voice_fallback.py`

- Calls the existing local Sarvam gateway at `http://127.0.0.1:8091` by default.
- Uses the existing gateway bearer credential from `SARVAM_GATEWAY_API_KEY` or `GATEWAY_API_KEY`; it does not use or expose the Sarvam upstream API key.
- Builds STT multipart requests in memory and requests Sarvam TTS as MP3.
- Applies configurable timeouts, one attempt per fallback, bounded response reads, and thread-safe provider counters.

`SARVAM_GATEWAY_API_KEY` is the gateway's existing `GATEWAY_API_KEY`, not its
upstream `SARVAM_API_KEY`. The latter stays inside the gateway container.

### `test_voice_fallback.py`

- Adds controlled failure-injection tests for primary success, primary failure/fallback success, both failing safely, and the gateway auth/request contract. Tests mock the gateway and make no external provider calls.

### `TTS_SETUP.md`

- Added CLI instructions and Open WebUI connection guidance.

## Dependencies

The TTS project environment needs:

```bash
edge-tts
langdetect
```

Install through the Python interpreter in the active virtual environment:

```bash
source .venv/bin/activate
.venv/bin/python -m pip install edge-tts langdetect
```

The user previously ran `pip install langdetect edge-tts` and received `externally-managed-environment`, even though the prompt displayed `(.venv)`. Verify that the shell is actually using this project’s virtual environment:

```bash
python -c 'import sys; print(sys.executable); print(sys.prefix); print(sys.base_prefix)'
```

`sys.executable` should be inside this project’s `.venv`. Do not work around this error with `--break-system-packages`. If `.venv/bin/python -m pip` also reports the environment is externally managed, diagnose/recreate the virtual environment before proceeding.

## Start the service

From this directory. This host maps Docker's `host.docker.internal` to `172.17.0.1`:

```bash
STT_HOST=172.17.0.1 STT_PORT=5056 .venv/bin/python stt_server.py
TTS_HOST=172.17.0.1 TTS_PORT=5055 .venv/bin/python tts_server.py
```

Use `STT_API_KEY` or `TTS_API_KEY` to enable optional Open WebUI bearer authentication. Provide the existing Sarvam gateway bearer key through a protected host process environment as `SARVAM_GATEWAY_API_KEY` (or `GATEWAY_API_KEY`) to enable fallback. `SARVAM_FALLBACK_ENABLED=false` disables fallback. Do not print or commit credentials. If a service is already running, stop it with Ctrl+C before restarting so the updated code is loaded. TTS reads `TTS_HOST`; setting `STT_HOST` for `tts_server.py` leaves it on the default `127.0.0.1`.

Optional provider settings:

```bash
SARVAM_GATEWAY_URL=http://127.0.0.1:8091
SARVAM_STT_FALLBACK_TIMEOUT_SECONDS=100
SARVAM_TTS_FALLBACK_TIMEOUT_SECONDS=135
EDGE_TTS_TIMEOUT_SECONDS=45
```

Fallback is active only when the existing gateway bearer key is present in the
host service environment. It remains disabled otherwise, so the primary
services continue to work without fallback configuration. Set
`SARVAM_FALLBACK_ENABLED=false` to roll back to primary-only behavior.

Fallback makes one attempt only after a primary provider exception. It does not retry indefinitely, and it does not call Sarvam just because the primary transcript looks wrong.

## Test the service

Check service health from the host:

```bash
curl -i http://172.17.0.1:5056/health
curl -i http://172.17.0.1:5055/health
```

Check that speech generation returns an MP3 response without saving it:

```bash
curl -sS -D - -o /dev/null \
  http://172.17.0.1:5055/v1/audio/speech \
  -H 'Authorization: Bearer replace-with-a-secret' \
  -H 'Content-Type: application/json' \
  -d '{"model":"auto","input":"મારું નામ પ્રિયાંશ છે. નમસ્તે.","voice":"auto-female","response_format":"mp3"}'
```

Expected TTS result: HTTP 200 and `Content-Type: audio/mpeg`. STT test commands and recorded verification details are in [STT_SETUP.md](STT_SETUP.md).

## Open WebUI settings

In Open WebUI, go to **Admin Settings → Audio**, select the **OpenAI** TTS engine, and configure:

- **API Base URL:** `http://host.docker.internal:5055/v1` on Docker Desktop. On Linux, use a host IP reachable from the container, or configure a host-gateway mapping. A shared Docker network service name is another option.
- **API Key:** same value as `TTS_API_KEY`.
- **TTS Model:** `auto`.
- **TTS Voice:** `auto-female` or `auto-male`.
- **Additional Parameters:** `{"response_format":"mp3"}`.

For Open WebUI STT settings, choose the OpenAI engine and set API Base URL to `http://host.docker.internal:5056/v1`, model `indicconformer-whisper-hybrid`, and leave language automatic. Leave API key blank unless `STT_API_KEY` is configured.

Do not use `localhost` as the Open WebUI API host when the TTS server runs outside its container: from Open WebUI, `localhost` refers to the Open WebUI container itself.

## Current limitations and follow-up

- Earlier STT HTTP tests passed on a temporary port 5057, including the Open WebUI-style async generator multipart request. The existing server on port 5056 was still running old code and could not be replaced from the execution environment; restart it to activate the fix and the three-language allowlist.
- Gateway source inspection confirmed the existing image exposes both authenticated routes, `/v1/audio/transcriptions` and `/v1/audio/speech`. `SARVAM_MODE=transcribe` is passed to the STT upstream request; the separate Bulbul v4 TTS route does not read that setting. The gateway bearer key is required for both. The image has no mounts and port 8091 is published on host loopback `127.0.0.1`.
- Inspected gateway values (no credentials): mode `transcribe`, STT model `saaras:v4`, language `unknown`; TTS route uses `bulbul:v4-flash`, returns `audio/mpeg`, and includes `gu-IN`, `hi-IN`, and `en-IN` in its language map.
- Direct gateway health/model/voice requests were not run because the tool approval for that network command was rejected. The fallback behavior is covered with mocked gateway responses; no billable Sarvam calls were made. Actual gateway authentication/network and real provider fallback remain to be verified with the existing secret at runtime.
- Local verification: `py_compile` passed and `python -m unittest -v test_voice_fallback` passed all 8 controlled tests. The tests cover binary chunked multipart parsing, primary success not calling Sarvam, injected primary failures, mocked fallback responses, sanitized errors when both providers fail, and bearer auth/request construction.
- The current TTS listener was previously observed on `127.0.0.1:5055` after starting it with the wrong variable `STT_HOST`; stop it and restart with `TTS_HOST=172.17.0.1` for Docker connectivity.
- Browser microphone behavior has not been verified. The browser automation host was unavailable. The Open WebUI request implementation was inspected, and its streaming request pattern was reproduced successfully against the patched STT server.
- The TTS adapter buffers the generated MP3 in memory before returning it; it avoids disk files but is not a chunked HTTP streaming implementation.
- `edge-tts` uses an online Microsoft Edge speech service, so the TTS host requires internet access and sends the text to that provider.
- Language identification can be unreliable for short or mixed-language prompts. The short `gujarati.wav` sample was constrained to Hindi after the allowlist change, while the longer Gujarati recording routes correctly.
- Open WebUI’s customer audio recording/transcription remains configured within Open WebUI. This adapter handles text-to-speech only.
- On Linux, confirm Docker can route to port 5055 on the host. If connection fails, check host firewall rules and Docker host-gateway/network configuration.
