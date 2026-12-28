# Local STT API for Open WebUI

## What it provides

`stt_server.py` exposes an OpenAI-compatible `POST /v1/audio/transcriptions`
endpoint. It reuses the IndicConformer and faster-whisper pipeline in
`test_stt.py`, keeps both models loaded for the life of the server, and defaults
to the existing hybrid automatic language detection. Gujarati and Hindi route
to IndicConformer when detected; Whisper is allowed to return English only.

The Open WebUI API restricts recognition to English (`en`), Gujarati (`gu`),
and Hindi (`hi`). It preserves the full IndicConformer score set for the
existing hybrid confidence calculation, but can only return Hindi or Gujarati
from IndicConformer; Whisper is permitted to return English only. Explicit
requests for Urdu or any other language code receive HTTP 400. The
`test_stt.py` CLI keeps its original all-language behavior.

When configured with `SARVAM_GATEWAY_API_KEY` (or `GATEWAY_API_KEY`), the API
tries Sarvam through the existing local gateway only if primary inference raises
an error. It does not fall back for a transcription that merely seems
linguistically wrong. Sarvam fallback is one bounded attempt and its transcript
must be identifiable as one of the enabled languages.

Uploads are decoded from memory. WAV/FLAC decoding uses `soundfile` and
`BytesIO`; unsupported formats are decoded by ffmpeg through stdin/stdout pipes.
No uploaded recording, decoded WAV, or intermediate audio is written to disk.

## Start

From this directory, using the existing Python 3.11.18 uv environment:

```bash
.venv/bin/python stt_server.py
```

Defaults are `172.17.0.1:5056` and the cached Whisper `small` model. Startup
loads both models once. Whisper is opened with `local_files_only=True`; missing
weights cause startup to fail rather than downloading them.

Optional settings:

```bash
STT_API_KEY='choose-a-secret' .venv/bin/python stt_server.py
STT_HOST=172.17.0.1 STT_PORT=5056 STT_WHISPER_MODEL=small .venv/bin/python stt_server.py
```

To enable fallback, pass the already-existing gateway bearer credential to the
host process without printing it, for example via a protected service
environment as `SARVAM_GATEWAY_API_KEY`. Set `SARVAM_FALLBACK_ENABLED=false` to
disable fallback. The default gateway URL is `http://127.0.0.1:8091`; override
with `SARVAM_GATEWAY_URL` only when the local port mapping differs. The default
fallback timeout is 100 seconds (`SARVAM_STT_FALLBACK_TIMEOUT_SECONDS`).

When `STT_API_KEY` is set, send `Authorization: Bearer <token>` on model and
transcription requests. Local testing does not require a key.

## API

Health check:

```bash
curl -i http://172.17.0.1:5056/health
```

Transcribe with automatic detection (default):

```bash
curl -sS -F file=@gujarati_long.wav \
  -F model=indicconformer-whisper-hybrid \
  -F response_format=verbose_json \
  http://172.17.0.1:5056/v1/audio/transcriptions
```

For a concise OpenAI-compatible response, omit `response_format` or pass
`response_format=json`; the result is `{"text":"..."}`. With
`response_format=verbose_json`, the result also includes `language`, `provider`,
`duration` in seconds, and `processing_duration` in seconds. An optional
`language` field accepts `auto` (default), `en`, `gu`, or `hi`. An optional
`prompt` is forwarded to Whisper.

Limits: 25 MiB request body, 120 seconds of decoded audio, and one inference at
a time. Concurrent inference requests receive HTTP 503 so the CPU models do
not run multiple times in parallel.

`/health` reports process-local primary/fallback request, success, failure, and
average latency counters without including request text, audio, or credentials.

## Open WebUI settings

In **Admin Settings → Audio**, choose the **OpenAI** speech-to-text engine:

- API Base URL: `http://host.docker.internal:5056/v1`
- API Key: blank when `STT_API_KEY` is unset; otherwise the same token
- STT Model: `indicconformer-whisper-hybrid`
- Audio upload format: multipart (OpenAI default)
- Language: automatic / unset

The Open WebUI container must be able to reach that URL. In this environment,
Docker resolves `host.docker.internal` to `172.17.0.1`. Do not put
`http://localhost:5056/v1` in Open WebUI because `localhost` inside Docker is
the container itself.

## Local verification performed

The server was started with the project `.venv` on `172.17.0.1:5056`. Its
health response was:

```json
{"status":"ok","models_loaded":true}
```

The `open-webui` container successfully fetched
`http://host.docker.internal:5056/health` and got the same response.

POST requests returned valid verbose JSON with these results:

| Recording | Detected language | Provider | Result |
| --- | --- | --- | --- |
| `gujarati_long.wav` | `gu` | `IndicConformer (rnnt)` | Success |
| `hindi.wav` | `hi` | `IndicConformer (rnnt)` | Success |
| `english.wav` | `en` | `Whisper (small)` | Success |
| `gujarati.wav` | `ru` | `Whisper (small)` | Transcribed, but short clip was misclassified |

In-memory decoding was also checked for `gujarati.wav` (WAV) and `hindi.wav`
(Ogg/Opus). The HTTP path does not create audio files; unsupported audio
decoding uses ffmpeg pipes rather than a temporary WAV path.

Open WebUI's browser microphone capture behavior was not tested. The API and
container network route were tested independently from browser recording UI.

## HTTP 400 follow-up: chunked multipart uploads

The Open WebUI transcription route in the running container was inspected. It
adds the uploaded file as an async generator to `aiohttp.FormData`, then posts
that form to `/audio/transcriptions`. This is a streaming multipart request and
uses chunked transfer encoding when the generated file length is not known up
front. The earlier STT handler treated a missing `Content-Length` as zero and
returned HTTP 400 without reading `Transfer-Encoding`; a raw chunked multipart
request reproduced that failure before the fix.

The handler now reads either a single `Content-Length` or
`Transfer-Encoding: chunked` body. It rejects requests that provide both,
duplicate lengths, or unsupported transfer encodings. Chunked size lines,
trailers and terminators are validated. Reads are bounded by the 25 MiB decoded
body cap, 10-second idle timeout, 60-second total timeout and a two-request
request semaphore that remains held through parsing and inference. The
multipart parser validates boundaries and limits the request to 100 unique
fields. Audio bytes stay in memory; ffmpeg input/output uses pipes.

The patch was tested using a second local listener on port 5057 because the
existing listener on 5056 was still held by the already-running server and
could not be stopped from the execution environment. Test results on 5057:

| Request | Result |
| --- | --- |
| Normal curl multipart with Content-Length | HTTP 200, valid verbose JSON |
| Raw chunked multipart with WAV | HTTP 200, valid verbose JSON |
| `aiohttp.FormData` async-generator upload matching Open WebUI's source | HTTP 200, valid transcription JSON |
| Missing file field | HTTP 400 JSON error |
| Empty file | HTTP 400 JSON error |
| Malformed multipart body | HTTP 400 JSON error |
| Missing body framing | HTTP 411 |
| Unsupported transfer encoding | HTTP 501 |
| Simultaneous Content-Length and Transfer-Encoding | HTTP 400 |
| MP3 upload | HTTP 200; Gujarati detected and routed to IndicConformer |
| Browser-format WebM/Opus decode | Decoded in memory through ffmpeg pipes |

Same-recording CLI and API comparisons agreed:

| Recording | CLI result | API result |
| --- | --- | --- |
| `gujarati_long.wav` | `gu`, IndicConformer RNNT, same Gujarati text | `gu`, IndicConformer RNNT, same text |
| `hindi.wav` | `hi`, IndicConformer RNNT, `मेरा नाम पियांश है` | Same language, provider and text |
| `english.wav` | `en`, Whisper small, `Mehul is sitting in front of me.` | Same language, provider and text |
| `gujarati.wav` | `ru`, Whisper small, `На ностер...` | Same language, provider and text |

The Cyrillic result is caused by the existing hybrid detector selecting
Russian/Whisper for the short `gujarati.wav` clip. The CLI and API received the
same file, produced matching outputs, and used the same in-memory sample values
for API preprocessing as the CLI file decoder for this WAV. No language-specific
override was added. The longer Gujarati clip routes correctly. No uploaded
recording or decoded audio file was created by these API tests.

Actual browser microphone playback/recording was not verified: the browser
automation host was unavailable, and the live Open WebUI endpoint remained
pointed at the old process on port 5056 during testing. The Open WebUI request
code's async-generator upload pattern was reproduced successfully against the
patched server on port 5057. Restart the existing server on 5056 with this
updated code, then test the microphone workflow in Open WebUI.

## Three-language allowlist update

For Open WebUI only, automatic routing now scores the same IndicConformer
language set as before for confidence but permits IndicConformer output only
for `gu` and `hi`. It permits Whisper output only for `en`. Explicit language
values outside `en`, `gu`, and `hi` are rejected. The CLI still keeps its
previous behavior.

Final local model checks with the restricted route returned:

| Recording | Language | Provider | Transcript |
| --- | --- | --- | --- |
| `gujarati_long.wav` | `gu` | IndicConformer RNNT | Gujarati transcript |
| `hindi.wav` | `hi` | IndicConformer RNNT | `मेरा नाम पियांश है` |
| `english.wav` | `en` | Whisper small | `Mehul is sitting in front of me.` |
| `gujarati.wav` | `hi` | IndicConformer RNNT | `नमस्ते` |

The short Gujarati recording is ambiguous and is now constrained to the allowed
Hindi/Gujarati recognizers, so it selects Hindi. It no longer selects Urdu or
Russian, but short clips can still be assigned to the wrong allowed language.
