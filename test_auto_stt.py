import argparse
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from test_stt import SUPPORTED_LANGUAGES, run_auto_stt


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Auto-detect spoken language across all 22 IndicConformer Indian languages "
            "and Whisper's 99 global languages, then transcribe."
        )
    )
    parser.add_argument("audio_path", help="Path to the input audio file (e.g. gujarati.wav)")
    parser.add_argument(
        "--decoding",
        choices=("ctc", "rnnt"),
        default="rnnt",
        help="IndicConformer decoding strategy (default: rnnt)",
    )
    parser.add_argument(
        "--whisper-model",
        default="small",
        help="faster-whisper model name for language detection and non-Indic STT (default: small)",
    )
    parser.add_argument(
        "--langs",
        default=None,
        help=(
            "Optional comma-separated subset of IndicConformer language codes "
            "(default: all 22 supported languages)"
        ),
    )
    parser.add_argument(
        "--prompt",
        default=None,
        help="Optional initial prompt hint passed to Whisper for non-Indic transcription",
    )
    args = parser.parse_args()

    if args.langs is None:
        args.indic_langs = SUPPORTED_LANGUAGES
    else:
        langs = tuple(lang.strip().lower() for lang in args.langs.split(",") if lang.strip())
        if not langs:
            parser.error("--langs must contain at least one language code")
        invalid = [lang for lang in langs if lang not in SUPPORTED_LANGUAGES]
        if invalid:
            parser.error(
                f"unsupported language code(s): {', '.join(invalid)} "
                f"(supported: {', '.join(SUPPORTED_LANGUAGES)})"
            )
        args.indic_langs = langs
    return args


def main() -> int:
    args = parse_args()

    audio_path = Path(args.audio_path).expanduser()
    if not audio_path.is_file():
        print(
            f"Error: audio file not found: '{audio_path}'\n"
            f"Provide an existing audio file path, e.g.:\n"
            f"  python {Path(__file__).name} gujarati.wav",
            file=sys.stderr,
        )
        return 1

    _, _, text = run_auto_stt(
        audio_path=audio_path,
        decoding=args.decoding,
        whisper_model=args.whisper_model,
        indic_langs=args.indic_langs,
        prompt=args.prompt,
    )
    print("\nTranscription:", text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
