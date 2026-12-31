import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import soundfile as sf
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
LOCAL_MODEL_DIR = SCRIPT_DIR / "IndicConformer"
TARGET_SAMPLE_RATE = 16000
DEFAULT_FRAME_DURATION_MS = 0.08

SUPPORTED_LANGUAGES = (
    "as", "bn", "brx", "doi", "gu", "hi", "kn", "kok", "ks", "mai", "ml",
    "mni", "mr", "ne", "or", "pa", "sa", "sat", "sd", "ta", "te", "ur",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Transcribe an audio file with automatic language detection across all "
            "22 IndicConformer Indian languages and Whisper's 99 global languages."
        )
    )
    parser.add_argument("audio_path", help="Path to the input audio file (e.g. test.wav)")
    parser.add_argument(
        "language",
        nargs="?",
        default="auto",
        metavar="language",
        help=(
            "Language code or 'auto' (default: auto). "
            f"IndicConformer languages: {', '.join(SUPPORTED_LANGUAGES)}. "
            "Any other Whisper ISO code (e.g. en, fr, es, de, ja) uses Whisper."
        ),
    )
    parser.add_argument(
        "decoding_pos",
        nargs="?",
        choices=("ctc", "rnnt"),
        default=None,
        metavar="decoding",
        help="Optional positional IndicConformer decoding strategy: ctc or rnnt (default: rnnt)",
    )
    parser.add_argument(
        "--decoding",
        dest="decoding_flag",
        choices=("ctc", "rnnt"),
        default=None,
        help="IndicConformer decoding strategy (default: rnnt)",
    )
    parser.add_argument(
        "--whisper-model",
        default="small",
        help="faster-whisper model name for language detection and non-Indic STT (default: small)",
    )
    parser.add_argument(
        "--prompt",
        default=None,
        help="Optional initial prompt hint passed to Whisper",
    )
    args = parser.parse_args()
    if args.decoding_pos and args.decoding_flag and args.decoding_pos != args.decoding_flag:
        parser.error(
            f"conflicting decoding arguments: '{args.decoding_pos}' and '--decoding {args.decoding_flag}'"
        )
    args.decoding = args.decoding_flag or args.decoding_pos or "rnnt"
    args.language = args.language.strip().lower()
    return args


def score_indic_languages(model, enc_out, langs=SUPPORTED_LANGUAGES) -> dict[str, dict[str, float]]:
    """Score IndicConformer languages using masked CTC frame log-probabilities."""
    raw_lp = model.models["ctc_decoder"].run(["logprobs"], {"encoder_output": enc_out})[0]
    scores: dict[str, dict[str, float]] = {}

    for lang in langs:
        lp = torch.from_numpy(raw_lp[:, :, model.language_masks[lang]]).log_softmax(dim=-1)[0]
        max_lp, idx = lp.max(dim=-1)
        non_blank = idx != model.config.BLANK_ID
        nb_mean = max_lp[non_blank].mean().item() if non_blank.any() else -9.0
        mean_all = max_lp.mean().item()
        scores[lang] = {
            "mean_all": mean_all,
            "nb_mean": nb_mean,
            "nb_frames": float(non_blank.sum().item()),
        }

    return scores


def transcribe_with_whisper(
    audio_np,
    language: str,
    whisper_model: str = "small",
    whisper=None,
    prompt: str | None = None,
) -> str:
    if whisper is None:
        from faster_whisper import WhisperModel

        whisper = WhisperModel(whisper_model, device="cpu", compute_type="int8")
    segments, _ = whisper.transcribe(
        audio_np,
        language=language,
        beam_size=5,
        vad_filter=False,
        initial_prompt=prompt,
    )
    return " ".join(segment.text.strip() for segment in segments).strip()


def run_auto_stt(
    audio_path: Path,
    decoding: str = "rnnt",
    whisper_model: str = "small",
    indic_langs=SUPPORTED_LANGUAGES,
    prompt: str | None = None,
) -> tuple[str, str, str]:
    """Auto-detect language across IndicConformer (22) + Whisper (99) and transcribe."""
    from faster_whisper import WhisperModel

    wav = load_audio(audio_path)
    print(f"Loading Whisper ({whisper_model})...")
    whisper = WhisperModel(whisper_model, device="cpu", compute_type="int8")
    print(f"Loading IndicConformer from local folder: {LOCAL_MODEL_DIR}")
    indic_model = load_local_model(LOCAL_MODEL_DIR)
    return run_auto_stt_loaded(
        wav, whisper, indic_model, decoding=decoding, whisper_model=whisper_model,
        indic_langs=indic_langs, prompt=prompt,
    )


def run_auto_stt_loaded(
    wav: torch.Tensor,
    whisper,
    indic_model,
    decoding: str = "rnnt",
    whisper_model: str = "small",
    indic_langs=SUPPORTED_LANGUAGES,
    prompt: str | None = None,
    whisper_langs: tuple[str, ...] | None = None,
    allowed_indic_langs: tuple[str, ...] | None = None,
) -> tuple[str, str, str]:
    """Run the existing hybrid language decision with already-loaded models."""
    audio_np = wav.squeeze(0).numpy()
    print("Detecting spoken language...")
    whisper_top, whisper_top_prob, all_probs = whisper.detect_language(audio=audio_np)
    top5 = ", ".join(f"{lang}:{prob:.2f}" for lang, prob in (all_probs or [])[:5])
    print(f"Whisper top5 -> {top5}")

    with torch.inference_mode():
        enc_out, enc_len = indic_model.encode(wav)
        scores = score_indic_languages(indic_model, enc_out, indic_langs)

    indic_set = set(indic_langs)
    allowed_indic_set = set(indic_langs if allowed_indic_langs is None else allowed_indic_langs)
    if not allowed_indic_set or not allowed_indic_set.issubset(indic_set):
        raise ValueError("allowed_indic_langs must be a non-empty subset of indic_langs.")
    whisper_prob_map = dict(all_probs or [])
    indic_mass = sum(whisper_prob_map.get(lang, 0.0) for lang in indic_set)

    ranked_indic = sorted(scores.items(), key=lambda item: item[1]["mean_all"], reverse=True)
    allowed_ranked_indic = [item for item in ranked_indic if item[0] in allowed_indic_set]
    best_indic, best_stats = allowed_ranked_indic[0]
    best_all = best_stats["mean_all"]
    best_nb = best_stats["nb_mean"]
    top_all = ranked_indic[0][1]["mean_all"]
    second_all = ranked_indic[1][1]["mean_all"] if len(ranked_indic) > 1 else -9.0
    indic_gap = top_all - second_all

    top_indic_str = " | ".join(
        f"{lang}: all={s['mean_all']:.3f}, nb={s['nb_mean']:.3f}"
        for lang, s in ranked_indic[:5]
    )
    print(f"IndicConformer top5 -> {top_indic_str} (gap={indic_gap:.3f}, w_indic={indic_mass:.2f})")

    # Non-Indic speech (especially Indian-accented English) can still produce high
    # raw IndicConformer scores via phonetic transliteration, but the top Indic
    # languages cluster tightly (tiny gap) while Whisper strongly identifies the
    # non-Indic language. Conversely, short real Indic clips show a larger margin
    # between the winning Indic language and the runner-up even if Whisper misfires.
    whisper_allowed = whisper_langs is None or whisper_top in set(whisper_langs)
    use_whisper = (
        whisper_top not in indic_set
        and whisper_allowed
        and (
            (whisper_top_prob >= 0.50 and indic_gap < 0.02)
            or (
                whisper_top_prob >= 0.70
                and indic_gap < 0.05
                and whisper_top_prob >= 2.0 * indic_mass
            )
            or whisper_top_prob >= 0.85
        )
    )

    if use_whisper:
        provider = f"Whisper ({whisper_model})"
        print(f"Detected language: {whisper_top} (whisper_prob={whisper_top_prob:.2f})")
        print(f"STT provider: {provider}")
        text = transcribe_with_whisper(
            audio_np,
            language=whisper_top,
            whisper_model=whisper_model,
            whisper=whisper,
            prompt=prompt,
        )
        return whisper_top, provider, text

    provider = f"IndicConformer ({decoding})"
    print(f"Detected language: {best_indic} (all={best_all:.3f}, nb={best_nb:.3f})")
    print(f"STT provider: {provider}")
    with torch.inference_mode():
        if decoding == "rnnt":
            text = indic_model._rnnt_decode(enc_out, enc_len, best_indic)
        else:
            text = indic_model._ctc_decode(enc_out, enc_len, best_indic)
    return best_indic, provider, text


def load_local_model(
    model_dir: Path,
    rnnt_languages: tuple[str, ...] | None = None,
    intra_op_num_threads: int | None = None,
):
    if rnnt_languages is not None:
        rnnt_languages = tuple(dict.fromkeys(rnnt_languages))
        unsupported = sorted(set(rnnt_languages) - set(SUPPORTED_LANGUAGES))
        if unsupported:
            raise ValueError(
                f"Unsupported RNNT language head(s): {', '.join(unsupported)}. "
                f"Supported languages: {', '.join(SUPPORTED_LANGUAGES)}."
            )

    config_path = model_dir / "config.json"
    model_file = model_dir / "model_onnx.py"
    if not config_path.is_file() or not model_file.is_file():
        raise FileNotFoundError(
            f"Local IndicConformer model not found or incomplete at: {model_dir}"
        )

    model_dir_str = str(model_dir.resolve())
    if model_dir_str not in sys.path:
        sys.path.insert(0, model_dir_str)

    from model_onnx import IndicASRConfig, IndicASRModel

    cfg_data = json.loads(config_path.read_text(encoding="utf-8"))
    cfg_data.pop("auto_map", None)
    cfg_data.setdefault("FRAME_DURATION_MS", DEFAULT_FRAME_DURATION_MS)

    config = IndicASRConfig(ts_folder=model_dir_str, **cfg_data)
    model = IndicASRModel(
        config,
        rnnt_languages=rnnt_languages,
        intra_op_num_threads=intra_op_num_threads,
    )
    model.eval()
    return model


def load_audio(audio_path: Path) -> torch.Tensor:
    try:
        audio, sample_rate = sf.read(str(audio_path), dtype="float32", always_2d=True)
    except sf.LibsndfileError:
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            raise RuntimeError(
                f"Could not read '{audio_path}' with soundfile and ffmpeg is not installed."
            )
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as tmp:
            proc = subprocess.run(
                [
                    ffmpeg,
                    "-y",
                    "-i",
                    str(audio_path),
                    "-ac",
                    "1",
                    "-ar",
                    str(TARGET_SAMPLE_RATE),
                    "-f",
                    "wav",
                    tmp.name,
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                text=True,
                check=False,
            )
            if proc.returncode != 0:
                raise RuntimeError(
                    f"ffmpeg failed to decode '{audio_path}': {proc.stderr.strip()}"
                )
            audio, sample_rate = sf.read(tmp.name, dtype="float32", always_2d=True)

    if audio.size == 0:
        raise ValueError(f"Audio file is empty: {audio_path}")

    # Convert stereo/multi-channel to mono
    audio = audio.mean(axis=1)
    wav = torch.from_numpy(audio).unsqueeze(0)

    # Resample to 16 kHz if needed
    if sample_rate != TARGET_SAMPLE_RATE:
        import torchaudio

        wav = torchaudio.functional.resample(wav, sample_rate, TARGET_SAMPLE_RATE)

    return wav


def load_audio_bytes(audio_bytes: bytes, source_name: str = "audio") -> torch.Tensor:
    """Decode uploaded audio bytes in memory and normalize to mono 16 kHz."""
    import io

    if not audio_bytes:
        raise ValueError("Audio upload is empty.")
    try:
        info = sf.info(io.BytesIO(audio_bytes))
        if info.duration > 120:
            raise ValueError("Audio exceeds the 120-second limit.")
        audio, sample_rate = sf.read(io.BytesIO(audio_bytes), dtype="float32", always_2d=True)
    except ValueError:
        raise
    except (sf.LibsndfileError, RuntimeError):
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            raise RuntimeError(
                f"Could not decode '{source_name}' with soundfile and ffmpeg is not installed."
            )
        proc = subprocess.run(
            [ffmpeg, "-v", "error", "-i", "pipe:0", "-t", "121", "-ac", "1", "-ar",
             str(TARGET_SAMPLE_RATE), "-f", "wav", "pipe:1"],
            input=audio_bytes,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )
        if proc.returncode != 0:
            detail = proc.stderr.decode("utf-8", errors="replace").strip()
            raise ValueError(f"Could not decode uploaded audio: {detail[-1000:]}")
        audio, sample_rate = sf.read(io.BytesIO(proc.stdout), dtype="float32", always_2d=True)

    if audio.size == 0:
        raise ValueError("Audio upload contains no samples.")
    audio = audio.mean(axis=1)
    wav = torch.from_numpy(audio).unsqueeze(0)
    if sample_rate != TARGET_SAMPLE_RATE:
        import torchaudio

        wav = torchaudio.functional.resample(wav, sample_rate, TARGET_SAMPLE_RATE)
    return wav


def main() -> int:
    args = parse_args()

    audio_path = Path(args.audio_path).expanduser()
    if not audio_path.is_file():
        print(
            f"Error: audio file not found: '{audio_path}'\n"
            f"Provide an existing audio file path, e.g.:\n"
            f"  python {Path(__file__).name} /path/to/audio.wav {args.language}",
            file=sys.stderr,
        )
        return 1

    if args.language == "auto":
        _, _, result = run_auto_stt(
            audio_path=audio_path,
            decoding=args.decoding,
            whisper_model=args.whisper_model,
            prompt=args.prompt,
        )
        print("\nTranscription:", result)
        return 0

    wav = load_audio(audio_path)

    if args.language in SUPPORTED_LANGUAGES:
        print(f"Loading IndicConformer from local folder: {LOCAL_MODEL_DIR}")
        model = load_local_model(LOCAL_MODEL_DIR)
        print(f"Transcribing '{audio_path}' (lang={args.language}, decoding={args.decoding})...")
        with torch.inference_mode():
            result = model(wav, args.language, args.decoding)
    else:
        print(f"Loading Whisper ({args.whisper_model})...")
        print(f"Transcribing '{audio_path}' (lang={args.language})...")
        result = transcribe_with_whisper(
            wav.squeeze(0).numpy(),
            language=args.language,
            whisper_model=args.whisper_model,
            prompt=args.prompt,
        )

    print("\nTranscription:", result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
