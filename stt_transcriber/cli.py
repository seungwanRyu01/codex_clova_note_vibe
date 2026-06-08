import argparse
from pathlib import Path
from typing import Iterable

from .engine import FasterWhisperTranscriber
from .files import SUPPORTED_EXTENSIONS, parse_formats
from .runner import run_transcription


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m stt_transcriber",
        description="Transcribe audio files locally with Whisper.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    transcribe = subparsers.add_parser("transcribe", help="transcribe an audio file or folder")
    transcribe.add_argument("input", type=Path, help="audio file or folder to transcribe")
    transcribe.add_argument("--model", default="small", help="Whisper model name")
    transcribe.add_argument(
        "--language",
        default="auto",
        help="language code, or auto for automatic detection",
    )
    transcribe.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="directory where transcript files will be written",
    )
    transcribe.add_argument(
        "--recursive",
        action="store_true",
        help="recursively scan folders for supported audio files",
    )
    transcribe.add_argument(
        "--formats",
        default="txt,json",
        help="comma-separated output formats: txt,json",
    )
    transcribe.add_argument(
        "--on-conflict",
        choices=("skip", "overwrite", "rename"),
        default="skip",
        help="what to do when output files already exist",
    )
    transcribe.add_argument(
        "--fail-policy",
        choices=("continue", "abort"),
        default="continue",
        help="what to do when one file fails",
    )
    transcribe.set_defaults(func=_run_transcribe)
    return parser


def main(argv: Iterable[str] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except ValueError as exc:
        parser.error(str(exc))
    except RuntimeError as exc:
        parser.exit(1, f"error: {exc}\n")
    return 1


def _run_transcribe(args: argparse.Namespace) -> int:
    formats = parse_formats(args.formats)
    transcriber = FasterWhisperTranscriber(model=args.model)
    summary = run_transcription(
        input_path=args.input,
        transcriber=transcriber,
        formats=formats,
        language=args.language,
        output_dir=args.output_dir,
        recursive=args.recursive,
        on_conflict=args.on_conflict,
        fail_policy=args.fail_policy,
    )
    _print_summary(summary.outcomes)
    return 1 if summary.failed_count else 0


def _print_summary(outcomes) -> None:
    processed = sum(1 for outcome in outcomes if outcome.status == "processed")
    skipped = sum(1 for outcome in outcomes if outcome.status == "skipped")
    failed = sum(1 for outcome in outcomes if outcome.status == "failed")

    print(f"Processed: {processed}")
    print(f"Skipped: {skipped}")
    print(f"Failed: {failed}")

    if not outcomes:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        print(f"No supported audio files found. Supported extensions: {supported}")
        return

    for outcome in outcomes:
        if outcome.status == "processed":
            outputs = ", ".join(str(path) for path in outcome.outputs.values())
            print(f"OK {outcome.source_path} -> {outputs}")
        elif outcome.status == "skipped":
            print(f"SKIP {outcome.source_path}: {outcome.message}")
        else:
            print(f"FAIL {outcome.source_path}: {outcome.message}")
