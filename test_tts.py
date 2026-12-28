import argparse
import asyncio
import concurrent.futures
import os
import json
import shutil
import sys
import tempfile
import time
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import soundfile as sf

SCRIPT_DIR = Path(__file__).resolve().parent
LOCAL_TTS_DIR = SCRIPT_DIR / "IndicTTS"

RELEASE_BASE_URL = (
    "https://github.com/AI4Bharat/Indic-TTS/releases/download/v1-checkpoints-release"
)

SUPPORTED_LANGUAGES = (
    "as", "bn", "brx", "en", "en+hi", "gu", "hi", "kn",
    "ml", "mni", "mr", "or", "pa", "raj", "ta", "te",
)
ONLINE_TTS_LANGUAGES = ("en", "gu", "hi")

# Unicode script block ranges for automatic script-based language detection
SCRIPT_RANGES = (
    ("gu", 0x0A80, 0x0AFF),  # Gujarati
    ("pa", 0x0A00, 0x0A7F),  # Gurmukhi (Punjabi)
    ("bn", 0x0980, 0x09FF),  # Bengali / Assamese
    ("or", 0x0B00, 0x0B7F),  # Odia
    ("ta", 0x0B80, 0x0BFF),  # Tamil
    ("te", 0x0C00, 0x0C7F),  # Telugu
    ("kn", 0x0C80, 0x0CFF),  # Kannada
    ("ml", 0x0D00, 0x0D7F),  # Malayalam
    ("hi", 0x0900, 0x097F),  # Devanagari (Hindi / Marathi / Bodo / Rajasthani)
)


def detect_text_language(text: str) -> str:
    """Detect Indic-TTS languages from script; used by the local backend."""
    counts: dict[str, int] = {}
    for ch in text:
        cp = ord(ch)
        if ("a" <= ch <= "z") or ("A" <= ch <= "Z"):
            counts["en"] = counts.get("en", 0) + 1
            continue
        for lang, start, end in SCRIPT_RANGES:
            if start <= cp <= end:
                counts[lang] = counts.get(lang, 0) + 1
                break
    if not counts:
        return "en"
    return max(counts, key=counts.get)


def detect_global_language(text: str) -> str:
    """Detect a natural-language code for the online multilingual backend."""
    try:
        from langdetect import DetectorFactory, detect
    except ImportError as exc:
        raise RuntimeError("Global language detection requires langdetect. Install with: pip install langdetect") from exc
    DetectorFactory.seed = 0
    try:
        return detect(text).lower()
    except Exception as exc:
        raise ValueError("Could not detect the language. Provide a longer text sample.") from exc


def synthesize_online(text: str, lang: str, out_path: Path, speaker: str = "male") -> Path:
    """Synthesize using Edge's online voices. Output is MP3."""
    try:
        import edge_tts
    except ImportError as exc:
        raise RuntimeError("Online multilingual TTS requires edge-tts. Install with: pip install edge-tts") from exc

    voices = asyncio.run(edge_tts.list_voices())
    exact = [v for v in voices if v.get("Locale", "").lower() == lang.lower()]
    if not exact:
        exact = [v for v in voices if v.get("Locale", "").lower().split("-")[0] == lang.split("-")[0]]
    if not exact:
        raise ValueError(f"Detected language '{lang}', but the online provider has no matching voice.")
    gender = "Female" if speaker.lower() in {"female", "woman"} else "Male"
    selected = next((v for v in exact if v.get("Gender", "").lower() == gender.lower()), exact[0])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    edge_tts.Communicate(text, selected["ShortName"]).save_sync(str(out_path))
    print(f"Saved '{out_path}' using {selected['ShortName']} (detected language: {lang})")
    return out_path


def get_model_files(lang: str, tts_dir: Path = LOCAL_TTS_DIR) -> dict[str, Path]:
    lang_dir = tts_dir / lang
    return {
        "lang_dir": lang_dir,
        "tts_checkpoint": lang_dir / "fastpitch" / "best_model.pth",
        "tts_config": lang_dir / "fastpitch" / "config.json",
        "tts_speakers": lang_dir / "fastpitch" / "speakers.pth",
        "vocoder_checkpoint": lang_dir / "hifigan" / "best_model.pth",
        "vocoder_config": lang_dir / "hifigan" / "config.json",
    }


def is_model_ready(lang: str, tts_dir: Path = LOCAL_TTS_DIR) -> bool:
    files = get_model_files(lang, tts_dir)
    required = (
        "tts_checkpoint",
        "tts_config",
        "vocoder_checkpoint",
        "vocoder_config",
    )
    return all(files[k].is_file() and files[k].stat().st_size > 0 for k in required)


def _resolve_download_url(lang: str) -> tuple[str, int, bool]:
    archive_name = urllib.parse.quote(f"{lang}.zip")
    url = f"{RELEASE_BASE_URL}/{archive_name}"
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        final_url = resp.geturl()
        size = int(resp.headers.get("Content-Length", "0"))
        accept_ranges = resp.headers.get("Accept-Ranges", "").lower() == "bytes"
    return final_url, size, accept_ranges


def _download_chunk(
    url: str,
    part_path: Path,
    start: int,
    end: int,
    retries: int = 4,
) -> int:
    expected = end - start + 1
    existing = part_path.stat().st_size if part_path.is_file() else 0
    if existing == expected:
        return existing

    for attempt in range(1, retries + 1):
        try:
            cur_start = start + existing
            req = urllib.request.Request(
                url,
                headers={
                    "Range": f"bytes={cur_start}-{end}",
                    "User-Agent": "Mozilla/5.0",
                },
            )
            mode = "ab" if existing > 0 else "wb"
            with urllib.request.urlopen(req, timeout=60) as resp, open(part_path, mode) as out:
                while True:
                    buf = resp.read(1024 * 256)
                    if not buf:
                        break
                    out.write(buf)
                    existing += len(buf)
            if existing == expected:
                return existing
            raise IOError(f"Short read: got {existing}/{expected} bytes")
        except Exception as exc:
            if attempt == retries:
                raise RuntimeError(
                    f"Failed downloading range {start}-{end} after {retries} attempts: {exc}"
                ) from exc
            time.sleep(2 * attempt)
    return existing


def download_language_model(
    lang: str,
    tts_dir: Path = LOCAL_TTS_DIR,
    workers: int = 8,
    keep_zip: bool = False,
) -> None:
    """Download and extract an AI4Bharat/Indic-TTS v1 language checkpoint."""
    if lang not in SUPPORTED_LANGUAGES:
        raise ValueError(
            f"Unsupported language '{lang}'. Supported: {', '.join(SUPPORTED_LANGUAGES)}"
        )

    tts_dir.mkdir(parents=True, exist_ok=True)
    zip_path = tts_dir / f"{lang}.zip"
    parts_dir = tts_dir / f".{lang}_parts"

    print(f"Resolving official AI4Bharat/Indic-TTS release URL for '{lang}'...")
    final_url, total_size, accept_ranges = _resolve_download_url(lang)
    print(f"Archive size: {total_size / (1024 * 1024):.1f} MB (range={accept_ranges})")

    t0 = time.time()
    if accept_ranges and total_size > 16 * 1024 * 1024 and workers > 1:
        parts_dir.mkdir(parents=True, exist_ok=True)
        chunk_size = (total_size + workers - 1) // workers
        ranges = []
        for idx in range(workers):
            start = idx * chunk_size
            end = min(total_size - 1, (idx + 1) * chunk_size - 1)
            if start <= end:
                ranges.append((idx, start, end))

        print(f"Downloading in {len(ranges)} parallel streams...")
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(ranges)) as pool:
            futs = {
                pool.submit(_download_chunk, final_url, parts_dir / f"part_{idx:02d}", s, e): idx
                for idx, s, e in ranges
            }
            for fut in concurrent.futures.as_completed(futs):
                idx = futs[fut]
                nbytes = fut.result()
                print(f"  Chunk {idx + 1}/{len(ranges)} complete ({nbytes / (1024 * 1024):.1f} MB)")

        print("Assembling archive...")
        with open(zip_path, "wb") as out:
            for idx, _, _ in ranges:
                part_file = parts_dir / f"part_{idx:02d}"
                with open(part_file, "rb") as src:
                    shutil.copyfileobj(src, out, length=1024 * 1024)
        shutil.rmtree(parts_dir, ignore_errors=True)
    else:
        print("Downloading single stream...")
        req = urllib.request.Request(final_url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=120) as resp, open(zip_path, "wb") as out:
            shutil.copyfileobj(resp, out, length=1024 * 1024)

    elapsed = time.time() - t0
    speed_mb = (total_size / (1024 * 1024)) / max(elapsed, 0.001)
    print(f"Downloaded {zip_path.name} in {elapsed:.1f}s ({speed_mb:.2f} MB/s)")

    print(f"Extracting into {tts_dir}...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(tts_dir)

    if not keep_zip and zip_path.is_file():
        zip_path.unlink()

    if not is_model_ready(lang, tts_dir):
        raise RuntimeError(f"Extraction finished, but expected files missing under {tts_dir / lang}")
    print(f"Model '{lang}' ready at {tts_dir / lang}")


def _resolve_speaker_name(synthesizer, requested: str | None) -> str | None:
    tts_model = getattr(synthesizer, "tts_model", None)
    speaker_manager = getattr(tts_model, "speaker_manager", None)
    name_to_id = getattr(speaker_manager, "name_to_id", None) if speaker_manager else None
    if not name_to_id:
        return None

    available = list(name_to_id.keys())
    if requested is None:
        return available[0]
    if requested in name_to_id:
        return requested

    req_lower = requested.lower()
    for name in available:
        if name.lower() == req_lower:
            return name
    for name in available:
        if req_lower in name.lower():
            return name

    raise ValueError(
        f"Speaker '{requested}' not found. Available speakers: {', '.join(available)}"
    )


def load_synthesizer(lang: str, tts_dir: Path = LOCAL_TTS_DIR):
    from TTS.utils.synthesizer import Synthesizer

    files = get_model_files(lang, tts_dir)
    if not is_model_ready(lang, tts_dir):
        raise FileNotFoundError(
            f"Local Indic-TTS model for '{lang}' not found at: {files['lang_dir']}\n"
            f"Run with --download to fetch it from AI4Bharat/Indic-TTS releases."
        )

    speakers_file = str(files["tts_speakers"]) if files["tts_speakers"].is_file() else None
    # Released configs contain training-machine paths to the speaker mapping.
    config = json.loads(files["tts_config"].read_text(encoding="utf-8"))
    def relocate_speakers(value):
        if isinstance(value, dict):
            for key, item in value.items():
                if key == "speakers_file":
                    value[key] = speakers_file
                else:
                    relocate_speakers(item)
        elif isinstance(value, list):
            for item in value:
                relocate_speakers(item)

    relocate_speakers(config)
    with tempfile.TemporaryDirectory(prefix="indic-tts-") as tmp:
        config_path = Path(tmp) / "config.json"
        config_path.write_text(json.dumps(config, ensure_ascii=False), encoding="utf-8")
        return Synthesizer(
            tts_checkpoint=str(files["tts_checkpoint"]),
            tts_config_path=str(config_path),
            tts_speakers_file=speakers_file,
            vocoder_checkpoint=str(files["vocoder_checkpoint"]),
            vocoder_config=str(files["vocoder_config"]),
            encoder_checkpoint=None,
            encoder_config=None,
            use_cuda=False,
        )


def synthesize_to_wav(
    text: str,
    lang: str,
    out_path: Path,
    speaker: str | None = "male",
    tts_dir: Path = LOCAL_TTS_DIR,
) -> tuple[Path, int, float]:
    text = text.strip()
    if not text:
        raise ValueError("Input text is empty.")

    print(f"Loading AI4Bharat Indic-TTS model '{lang}' on CPU...")
    synthesizer = load_synthesizer(lang, tts_dir)

    speaker_name = _resolve_speaker_name(synthesizer, speaker)
    speaker_label = speaker_name if speaker_name else "default"
    print(f"Synthesizing (lang={lang}, speaker={speaker_label}): {text}")

    t0 = time.time()
    wav = synthesizer.tts(text=text, speaker_name=speaker_name or "")
    elapsed = time.time() - t0

    audio = np.asarray(wav, dtype=np.float32)
    sample_rate = int(getattr(synthesizer, "output_sample_rate", 22050))
    if audio.size == 0:
        raise RuntimeError("TTS model returned empty audio.")

    peak = float(np.max(np.abs(audio)))
    if peak > 1.0:
        audio = audio / peak

    out_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_path), audio, sample_rate)
    duration = audio.shape[0] / float(sample_rate)
    print(f"Saved '{out_path}' ({duration:.2f}s audio, {sample_rate} Hz, generated in {elapsed:.2f}s)")
    return out_path, sample_rate, duration


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Automatic multilingual TTS with an online voice provider, or local AI4Bharat Indic-TTS."
        )
    )
    parser.add_argument(
        "text",
        nargs="?",
        help="Text to synthesize into speech (omit when using --download-only)",
    )
    parser.add_argument(
        "--lang",
        default="auto",
        help=(
            "Language code or 'auto' (automatic detection, default: auto). "
            f"Supported: {', '.join(SUPPORTED_LANGUAGES)}"
        ),
    )
    parser.add_argument(
        "--speaker",
        default="male",
        help="Speaker name/gender (e.g. male, female; default: male)",
    )
    parser.add_argument(
        "--out",
        default="output_tts.mp3",
        help="Output file path (online backend writes MP3; local backend writes WAV)",
    )
    parser.add_argument(
        "--backend", choices=("online", "indic"), default="online",
        help="TTS backend: online multilingual voices (default) or local AI4Bharat Indic-TTS",
    )
    parser.add_argument(
        "--download",
        action="store_true",
        help="Download the language checkpoint from AI4Bharat/Indic-TTS releases if missing",
    )
    parser.add_argument(
        "--download-only",
        action="store_true",
        help="Only download and extract the requested --lang checkpoint, then exit",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=8,
        help="Parallel download streams when fetching a model archive (default: 8)",
    )
    parser.add_argument(
        "--keep-zip",
        action="store_true",
        help="Keep the downloaded .zip archive after extraction",
    )
    parser.add_argument(
        "--list-langs",
        action="store_true",
        help="List supported languages and whether each is installed locally",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    if args.list_langs:
        print(f"Local TTS directory: {LOCAL_TTS_DIR}")
        for lang in SUPPORTED_LANGUAGES:
            status = "installed" if is_model_ready(lang) else "not downloaded"
            print(f"  {lang:6s} : {status}")
        return 0

    lang = args.lang.strip().lower()
    if args.download_only:
        if lang == "auto":
            print("Error: --download-only requires an explicit --lang (e.g. --lang gu).", file=sys.stderr)
            return 2
        download_language_model(lang, workers=args.workers, keep_zip=args.keep_zip)
        return 0

    if not args.text:
        print(
            "Error: provide text to synthesize, e.g.:\n"
            '  python test_tts.py "મારું નામ પ્રિયાંશ છે." --lang gu --out out_gu.wav',
            file=sys.stderr,
        )
        return 2

    if args.backend == "online":
        try:
            detected = detect_global_language(args.text) if lang == "auto" else lang
            if detected not in ONLINE_TTS_LANGUAGES:
                raise ValueError(
                    f"Language '{detected}' is not enabled for online TTS. "
                    f"Supported: {', '.join(ONLINE_TTS_LANGUAGES)}"
                )
            print(f"Detected text language: {detected}")
            synthesize_online(args.text, detected, Path(args.out).expanduser(), args.speaker)
        except (RuntimeError, ValueError, OSError) as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1
        return 0

    if lang == "auto":
        lang = detect_text_language(args.text)
        print(f"Detected text language from script: {lang}")

    if lang not in SUPPORTED_LANGUAGES:
        print(
            f"Error: unsupported language '{lang}'. Supported: {', '.join(SUPPORTED_LANGUAGES)}",
            file=sys.stderr,
        )
        return 2

    if not is_model_ready(lang):
        if args.download:
            download_language_model(lang, workers=args.workers, keep_zip=args.keep_zip)
        else:
            print(
                f"Error: AI4Bharat Indic-TTS model for '{lang}' is not downloaded yet.\n"
                f"Expected location: {LOCAL_TTS_DIR / lang}\n"
                f"Re-run with --download to fetch it automatically (~1.5 GB), e.g.:\n"
                f'  python {Path(__file__).name} "{args.text}" --lang {lang} --download',
                file=sys.stderr,
            )
            return 1

    synthesize_to_wav(
        text=args.text,
        lang=lang,
        out_path=Path(args.out).expanduser(),
        speaker=args.speaker,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
