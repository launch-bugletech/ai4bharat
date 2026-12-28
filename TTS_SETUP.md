# TTS setup

The CLI defaults to online speech generation restricted to English, Gujarati,
and Hindi. It detects the input language and selects a matching Microsoft Edge
online voice. Install the two
optional packages in the project environment:

```bash
pip install edge-tts langdetect
python test_tts.py 'Please explain transformer earthing in English.' --out english.mp3
python test_tts.py 'નમસ્તે, તમારું સ્વાગત છે.' --out gujarati.mp3
```

Online generation requires internet access and sends the text to the provider.
Language identification and voice availability are provider dependent; very
short text can be ambiguous, and an error is returned if no matching voice is
available. The generated file is MP3. `--speaker female` or `--speaker male`
chooses a matching voice when the provider offers one.

For the live TTS server and online CLI, only English, Gujarati, and Hindi are
enabled. Text detected as Urdu or another language is rejected instead of
selecting a voice for that language. The local `--backend indic` CLI still
retains the original AI4Bharat checkpoint list.

When a configured Edge TTS provider call fails, `tts_server.py` can fall back
once to Sarvam through the existing gateway. It sends text to Sarvam only after
an Edge failure. Unsupported language detection errors do not trigger fallback.

## Connect Open WebUI

`tts_server.py` exposes an OpenAI-compatible speech API and returns MP3 bytes
directly, so Open WebUI can play the result without a WAV/MP3 file being saved.
It does not depend on Open WebUI packages. Install `edge-tts` and `langdetect`
in this project's Python environment, then start the adapter on an address the
Open WebUI container can reach:

```bash
TTS_HOST=172.17.0.1 TTS_PORT=5055 TTS_API_KEY='choose-a-secret' python tts_server.py
```

For Sarvam fallback, expose the existing gateway bearer credential to the host
process as `SARVAM_GATEWAY_API_KEY` (or `GATEWAY_API_KEY`) using a protected
service environment; do not put it in source control or logs. Fallback is
enabled when the key is present and can be disabled with
`SARVAM_FALLBACK_ENABLED=false`. The default gateway URL is
`http://127.0.0.1:8091` (`SARVAM_GATEWAY_URL` overrides it). TTS fallback
timeout defaults to 135 seconds (`SARVAM_TTS_FALLBACK_TIMEOUT_SECONDS`); Edge
TTS has a 45-second per-operation timeout (`EDGE_TTS_TIMEOUT_SECONDS`). Each
provider is attempted once per request.

In Open WebUI, open **Admin Settings → Audio**, choose the **OpenAI** TTS
engine, and set:

- API Base URL: `http://host.docker.internal:5055/v1` (Docker Desktop), or the
  host IP / shared-network service name reachable from the container.
- API Key: the same value as `TTS_API_KEY`.
- TTS Model: `auto`.
- TTS Voice: `auto-female` or `auto-male`.
- Additional Parameters: `{"response_format":"mp3"}`.

On Linux, `host.docker.internal` may need a Docker host-gateway mapping; use
the host's reachable IP if it is not configured. Keep `TTS_API_KEY` set when
binding to `0.0.0.0`. The service also provides `/health` for a basic check.
The health response includes process-local provider counts, failures and
average latency; it never includes prompt text or credentials.

Use `--backend indic` to choose the local AI4Bharat backend. Its checkpoints
cover only the languages listed by `--list-langs`, and output is WAV:

The local CLI uses AI4Bharat Indic-TTS v1 FastPitch and HiFi-GAN checkpoints
with Coqui TTS on CPU. The project virtual environment is `.venv` (Python 3.11,
coqui-tts 0.29.0, PyTorch 2.5.1 CPU in the tested environment).

From this directory:

```bash
source .venv/bin/activate
python test_tts.py --list-langs
python test_tts.py 'નમસ્તે, તમારું સ્વાગત છે.' --backend indic --lang gu --out gujarati_tts.wav
python test_tts.py 'નમસ્તે' --backend indic --lang gu --speaker female --out female.wav
```

Gujarati is installed. To fetch another language from the official release:

```bash
python test_tts.py --lang hi --download-only
python test_tts.py 'नमस्ते' --backend indic --lang hi --out hindi_tts.wav
```

Downloads are large (roughly 1.5 GB per language). Checkpoints live under
`IndicTTS/<language>/{fastpitch,hifigan}/`. Keep the FastPitch speaker mapping
beside its checkpoint. The CLI relocates speaker paths from the released config
at load time without changing the original config.

The local backend detects languages from Unicode scripts. Languages sharing a
script require an explicit `--lang` for reliable selection. Use `--list-langs`
to see local availability.

If rebuilding the environment, install Python 3.11, libsndfile, and the
system audio dependencies needed by your platform. Install compatible CPU
PyTorch/torchaudio builds and coqui-tts 0.29.0, numpy and soundfile in a virtual
environment. For restricted environments where Numba cannot write its cache,
set `NUMBA_CACHE_DIR` to a writable directory before running.
