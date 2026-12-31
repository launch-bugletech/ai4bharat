# Akuntha AI voice services

This repository is the voice-services component of the larger Akuntha AI Assistant. It contains local HTTP services for speech-to-text (STT) and text-to-speech (TTS), Docker build/configuration files, and the IndicConformer ONNX loader used by STT.

## Contents

- [Project context](#project-context)
- [Service overview](#service-overview)
- [Model Downloads and Asset Preparation](#model-downloads-and-asset-preparation)
- [Quick Start — New Developer Setup](#quick-start--new-developer-setup)
- [API and Docker networking](#api-and-docker-networking)
- [Model loading and language routing](#model-loading-and-language-routing)
- [Known Limitations and Validation Status](#known-limitations-and-validation-status)
- [Security notes](#security-notes)

## Project context

The larger project has separate UI, assistant/API, model-provider, and voice-service roles:

- **OpenWebUI** provides the chat interface and may call the voice endpoints. It is not defined in this repository's Compose file, and its connection to these containers must be configured separately.
- **Akuntha Assistant Backend** is a sibling component. Its documented `/api/chat` endpoint forwards chat requests to OmniRoute; its STT/TTS adapters are prepared separately and are not invoked by `/api/chat`.
- **OmniRoute** manages external LLM provider access through an OpenAI-compatible API. It is not the STT/TTS service and does not provide the core assistant orchestration described by the sibling backend.
- **Sarvam Gateway** is an optional voice-provider fallback for STT and TTS. This Compose configuration leaves fallback disabled by default and does not manage the gateway.

These components are not all wired together by this repository. In particular, the Compose file creates only the STT and TTS services and their private Docker network.

## Service overview

| Service | Container port | Main route | Primary engine |
| --- | ---: | --- | --- |
| STT | 5056 | `POST /v1/audio/transcriptions` | IndicConformer for Hindi/Gujarati; faster-whisper for English |
| TTS | 5055 | `POST /v1/audio/speech` | Edge TTS |

Both services expose an unauthenticated `GET /health` endpoint. Compose has `expose` entries but no host `ports` mappings, so `http://127.0.0.1:5056` and `http://127.0.0.1:5055` do **not** reach these Compose services from the host by default.

The services join the Docker bridge network named `akuntha-voice`. A container attached to that network can use the Compose service names `stt` and `tts` as DNS names. This network is not configured to include OpenWebUI automatically.

## Model Downloads and Asset Preparation

The Docker images do not contain the large model weights. STT starts only when the required local assets and the cached faster-whisper model are available. No model downloads are performed by this setup guide.

### IndicConformer assets

The bundled `IndicConformer/README.md` identifies the model as **IndicConformer-600M-Multi** and lists the upstream repository `ai4bharat/indic-conformer-600m-multilingual` at [Hugging Face](https://huggingface.co/ai4bharat/indic-conformer-600m-multilingual). The bundled README does not pin a model revision. This repository also does not document an approved download command, an asset conversion procedure, or checksums. Confirm the expected revision and approved way to obtain the ONNX assets with the project maintainer before downloading or converting files; do not assume the latest upstream files are compatible.

The wrapper/configuration files are in this repository and are copied into the STT image. The bind-mounted host directory is only `IndicConformer/assets`. For the current STT server, it must contain at least:

```text
IndicConformer/
├── config.json                 # tracked project configuration
├── model_onnx.py               # tracked ONNX loader
└── assets/                     # bind-mounted from the host, read-only
    ├── preprocessor.ts
    ├── vocab.json
    ├── language_masks.json
    ├── encoder.onnx
    ├── ctc_decoder.onnx
    ├── rnnt_decoder.onnx
    ├── joint_enc.onnx
    ├── joint_pred.onnx
    ├── joint_pre_net.onnx
    ├── joint_post_net_hi.onnx
    └── joint_post_net_gu.onnx
```

The server loads six shared ONNX components and the Hindi and Gujarati RNNT heads. CTC scoring still uses language masks for all 22 IndicConformer language labels. The other language-specific RNNT heads are not required by the server's current Hindi/Gujarati transcription route, although the standalone loader defaults to all 22 heads.

Set `INDICCONFORMER_ASSETS_DIR` to the host `IndicConformer/assets` directory. Compose mounts it at `/app/IndicConformer/assets` with read-only access. The STT image runs as UID 10001, so that user must be able to traverse the host directory and read every required file. Do not change host permissions blindly; have the asset owner provide suitable read/traverse access.

Check the runtime files without loading a model:

```bash
assets="${INDICCONFORMER_ASSETS_DIR:-./IndicConformer/assets}"
test -r IndicConformer/config.json
test -r IndicConformer/model_onnx.py
for file in preprocessor.ts vocab.json language_masks.json encoder.onnx ctc_decoder.onnx rnnt_decoder.onnx joint_enc.onnx joint_pred.onnx joint_pre_net.onnx joint_post_net_hi.onnx joint_post_net_gu.onnx; do
  test -r "$assets/$file" || { printf 'Missing or unreadable: %s\n' "$assets/$file" >&2; exit 1; }
done
```

This checks file presence/readability for the current service selection. It does not verify model compatibility or integrity.

### faster-whisper `small` cache

`requirements.txt` pins the Python package `faster-whisper==1.2.1`; `.env.example` selects the model name `small`. The server constructs faster-whisper with `device="cpu"`, `compute_type="int8"`, and `local_files_only=True`. It will not fetch a missing model at startup.

The expected cache layout is recorded in `.env.example` as:

```text
<WHISPER_CACHE_DIR>/hub/models--Systran--faster-whisper-small
```

The expected cache namespace indicates `Systran/faster-whisper-small`, but no model revision, checksum, approved acquisition procedure, or download command is pinned in this repository. Confirm these with the project maintainer before preparing a new cache. Do not treat the Python package version as a model version.

Set `WHISPER_CACHE_DIR` to the **parent directory containing `hub/`**, not to `hub/` itself. Compose mounts this directory at `/models/huggingface`; the container path then resolves to `/models/huggingface/hub/models--Systran--faster-whisper-small`. The mount is read/write in Compose, but local-only loading does not require downloads or cache writes. The cache and its files must be readable by UID 10001.

Verify the expected directory exists before starting STT:

```bash
cache="${WHISPER_CACHE_DIR:?Set WHISPER_CACHE_DIR to the Hugging Face cache parent}"
test -d "$cache/hub/models--Systran--faster-whisper-small" || {
  printf 'faster-whisper small cache is missing under %s\n' "$cache/hub" >&2
  exit 1
}
```

A directory check is not a complete integrity test. Missing, incomplete, or incompatible model files will prevent STT startup or inference.

## Quick Start — New Developer Setup

Run these steps from a fresh clone. Model assets and the faster-whisper cache are external local prerequisites; step 3 may require project-maintainer confirmation before setup can be completed.

1. **Clone this repository.** The configured Git remote was verified from this checkout:

   ```bash
   git clone https://github.com/priyanshmashar-2625/ai4bharat.git ai4bharat-models
   cd ai4bharat-models
   ```

2. **Install prerequisites.** Install Git, Docker Engine, and the Docker Compose plugin. Confirm the Docker daemon is running and your account can access it. The container build uses Python 3.11 and installs the pinned dependencies from `requirements.txt`; a host Python environment is not needed for the Docker workflow. The optional standalone/local IndicTTS CLI has separate Python dependency needs documented in `requirements-indictts.txt` and is not part of Compose.

3. **Obtain model assets.** Follow [Model Downloads and Asset Preparation](#model-downloads-and-asset-preparation). Confirm the IndicConformer revision/acquisition procedure and faster-whisper cache procedure with the maintainer if they are not already supplied. Do not start STT until every required file is present and readable.

4. **Configure `.env`.** Copy the template and edit it for your machine:

   ```bash
   cp .env.example .env
   ```

   Set unique, private values for `STT_API_KEY` and `TTS_API_KEY`. Set `INDICCONFORMER_ASSETS_DIR` to the local assets folder (default `./IndicConformer/assets`). Replace the example `WHISPER_CACHE_DIR` with the Hugging Face cache parent on your machine. Keep `SARVAM_FALLBACK_ENABLED=false` unless a reachable gateway and valid gateway bearer key have been explicitly configured. `.env` is ignored by Git; do not commit it.

5. **Validate Compose configuration without starting containers.**

   ```bash
   docker compose config --quiet
   ```

   This checks Compose interpolation. Separately run the asset presence checks above; Compose configuration validation does not prove the model files are complete or compatible.

6. **Build the service images.** This builds both images but does not start containers or download model weights:

   ```bash
   docker compose build tts stt
   ```

7. **Start TTS first.** TTS uses Edge TTS over the network and does not load IndicConformer or faster-whisper models:

   ```bash
   docker compose up -d tts
   ```

8. **Start STT only when current resources are sufficient.** STT eagerly loads IndicConformer and faster-whisper during startup. There is no measured safe RAM threshold in this repository. Check current host resources and monitor startup before enabling it on a constrained machine:

   ```bash
   docker compose up -d stt
   ```

9. **Verify container health.** Inspect Compose state and health status:

   ```bash
   docker compose ps
   ```

   The STT health check has a 300-second start period because startup loads models. If a service is unhealthy, inspect its logs:

   ```bash
   docker compose logs --tail=100 stt tts
   ```

10. **Connect OpenWebUI separately.** Configure the OpenWebUI deployment to reach this service network and set its appropriate STT/TTS API settings for the installed OpenWebUI version. A client container must be attached to `akuntha-voice`; then it can resolve `stt` and `tts`. This Compose file does not attach OpenWebUI, publish host ports, or configure OpenWebUI. Make any persistent network/configuration change in the OpenWebUI deployment itself, not by assuming a localhost address will work.

To stop these Compose project services later, run `docker compose down` from this folder. This command is not part of validation and was not run while preparing this documentation.

## API and Docker networking

### Health checks

`docker compose ps` is the first check and shows each service's state and health when its health check has started. The health endpoints are unauthenticated and do not synthesize speech or perform STT inference. From a network-connected client container, use:

```bash
curl -fsS http://stt:5056/health
curl -fsS http://tts:5055/health
```

From an already connected client container, the same health routes can be called at `http://stt:5056/health` and `http://tts:5055/health`. No host port is required or created.

### Authenticated API requests

Compose requires both API key values and passes them into the respective containers. When calling the service, send the corresponding bearer token. Keep real keys in a protected client environment; do not paste them into source, shell history, or logs.

From a client container attached to `akuntha-voice`, the STT API accepts multipart audio:

```bash
curl -fsS 'http://stt:5056/v1/audio/transcriptions' \
  -H "Authorization: Bearer ${STT_API_KEY}" \
  -F 'file=@sample.wav' \
  -F 'language=auto' \
  -F 'response_format=json'
```

The TTS API returns MP3 audio. This example writes it in the client container's current directory:

```bash
curl -fsS 'http://tts:5055/v1/audio/speech' \
  -H "Authorization: Bearer ${TTS_API_KEY}" \
  -H 'Content-Type: application/json' \
  --data '{"input":"નમસ્તે","language":"gu"}' \
  --output speech.mp3
```

`${STT_API_KEY}` and `${TTS_API_KEY}` must already be present in the client process environment; Compose's `.env` interpolation does not automatically export them into an unrelated shell or container. These APIs are not directly reachable from the host unless a host port mapping is deliberately added to the Compose configuration.

## Model loading and language routing

- **Hindi (`hi`) and Gujarati (`gu`) STT:** the server selects these two IndicConformer RNNT heads.
- **English STT:** faster-whisper `small` handles English and participates in automatic language routing.
- **Automatic STT:** the service compares all-language CTC scores/masks and faster-whisper language evidence, then routes to the configured provider. Explicit server languages are limited to `en`, `hi`, and `gu`.
- **IndicConformer scope:** CTC language scoring and masks cover 22 language labels. That detection/scoring coverage does not mean this server exposes accurate RNNT transcription for all 22 languages; its current Indic RNNT transcription route is Hindi and Gujarati only.
- **ONNX sessions:** the loader keeps six shared sessions (encoder, CTC decoder, RNNT decoder, joint encoder, joint predictor, and joint pre-net) and the server selects Hindi and Gujarati joint post-net heads: eight sessions total.
- **ONNX threads:** the server passes `intra_op_num_threads=1` to each selected session. Other ONNX Runtime settings are left at their defaults.
- **Loader compatibility:** callers that omit RNNT language selection retain the loader's all-22-head default. The standalone `test_stt.py` CLI does not expose subset selection and therefore uses the default.
- **Concurrency and upload handling:** STT inference is serialized through a one-request semaphore. Audio is decoded in memory; the server limits uploads to 25 MiB and audio duration to 120 seconds.
- **TTS language behavior:** TTS supports English, Hindi, and Gujarati language detection/selection and returns MP3 bytes. It relies on online Edge TTS for primary synthesis.

## Known Limitations and Validation Status

### Implemented

- OpenAI-compatible STT and TTS HTTP routes, bearer-key checks, health checks, and optional Sarvam fallback code are present.
- STT startup selects Hindi/Gujarati IndicConformer RNNT heads and retains all-language CTC scoring plus faster-whisper for English.
- Both Dockerfiles run under dedicated non-root users, drop Linux capabilities, and enable `no-new-privileges`.

### Historical or limited tests

- Repository history/notes record earlier successful STT API checks for English, Hindi, and Gujarati and previous direct Sarvam checks. Those results predate the current Docker configuration/code and are not current end-to-end validation.
- Mocked Sarvam fallback unit tests exist in `test_voice_fallback.py`; mocked tests do not establish live gateway reachability or credentials.
- Syntax/configuration checks recorded for recent changes are not a substitute for real model startup or provider testing.

### Pending validation

- Full STT container startup, peak/runtime memory (RSS), and performance/latency benchmarking remain pending. Historical observations on one laptop were approximately 2.9 GiB available RAM and 56 MiB free swap; they describe that earlier observation only, not a current requirement or safe threshold.
- Current Docker-based Hindi/Gujarati STT and TTS generation, pronunciation quality, and current OpenWebUI end-to-end behavior have not been established by this README.
- Edge TTS requires outbound network access; current provider availability and output quality must be checked in the intended environment.
- Sarvam fallback requires `SARVAM_FALLBACK_ENABLED=true`, a gateway URL reachable from the service container, and valid gateway bearer authentication. It is disabled by default in Compose and has not been validated against a live gateway here.

### Not configured here

- OpenWebUI is not part of this Compose project and is not automatically joined to `akuntha-voice`.
- Compose does not publish STT/TTS ports to the host. Other containers need network membership to use service-name DNS; this private-network setup is not a host API endpoint.
- The sibling Assistant Backend's adapters are documented as prepared but are not invoked by its `/api/chat` route. There is no voice-to-chat orchestration wired by this repository.
- No RAG/retrieval service, model download workflow, pinned model revision, or model checksum is configured here.

## Security notes

- Compose passes API keys through environment variables. Keep `.env` local and private; `.env.example` contains placeholders only.
- The STT asset mount is read-only. The Hugging Face cache is mounted read/write, but the service uses local-only model loading and should not download weights.
- Docker images use non-root users (STT UID 10001; TTS UID 10002), drop all capabilities, and set `no-new-privileges`.
- `127.0.0.1` inside a container refers to that same container. It is not the host, OpenWebUI, or the Sarvam Gateway.
- `.dockerignore` excludes local environment files, caches, model assets, generated audio, and build artifacts from the build context. Do not commit credentials, model weights, caches, or generated audio.
