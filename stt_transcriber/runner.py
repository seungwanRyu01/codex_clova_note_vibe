import shutil
from pathlib import Path
from typing import Callable, Optional, Protocol, Sequence

from .files import collect_input_files, plan_output_paths, write_transcript
from .models import FileOutcome, RunSummary, Transcript


class Transcriber(Protocol):
    model_name: str

    def transcribe(
        self,
        source_path: Path,
        language: Optional[str] = None,
        progress_callback: Optional[Callable] = None,
    ) -> Transcript:
        ...


def ensure_ffmpeg_available() -> None:
    if shutil.which("ffmpeg") is None:
        raise RuntimeError(
            "ffmpeg is required to process audio files, but it was not found in PATH. "
            "Install it first, for example with `brew install ffmpeg` on macOS."
        )


def run_transcription(
    input_path: Path,
    transcriber: Transcriber,
    formats: Sequence[str],
    language: str = "auto",
    output_dir: Path = None,
    recursive: bool = False,
    on_conflict: str = "skip",
    fail_policy: str = "continue",
    ffmpeg_checker: Callable[[], None] = ensure_ffmpeg_available,
) -> RunSummary:
    if fail_policy not in {"continue", "abort"}:
        raise ValueError(f"Unsupported failure policy: {fail_policy}")

    source_paths = collect_input_files(input_path, recursive=recursive)
    if source_paths:
        ffmpeg_checker()

    outcomes = []
    for source_path in source_paths:
        output_plan = plan_output_paths(
            source_path=source_path,
            formats=formats,
            output_dir=output_dir,
            on_conflict=on_conflict,
        )

        if output_plan.action == "skip":
            outcomes.append(
                FileOutcome(
                    source_path=source_path,
                    status="skipped",
                    outputs=output_plan.paths,
                    message=output_plan.message,
                )
            )
            continue

        try:
            transcript = transcriber.transcribe(source_path, language=language)
            write_transcript(transcript, output_plan.paths)
            outcomes.append(
                FileOutcome(source_path=source_path, status="processed", outputs=output_plan.paths)
            )
        except Exception as exc:
            outcomes.append(
                FileOutcome(source_path=source_path, status="failed", message=str(exc))
            )
            if fail_policy == "abort":
                break

    return RunSummary(outcomes=outcomes)
