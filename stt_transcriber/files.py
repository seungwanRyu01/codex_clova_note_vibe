import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

from .models import Transcript

SUPPORTED_EXTENSIONS = {"mp3", "wav", "m4a", "mp4", "webm", "flac", "ogg"}
SUPPORTED_FORMATS = {"txt", "json"}


@dataclass(frozen=True)
class OutputPlan:
    action: str
    paths: Dict[str, Path]
    message: str = ""


def parse_formats(value: str) -> Tuple[str, ...]:
    formats = tuple(part.strip().lower() for part in value.split(",") if part.strip())
    if not formats:
        raise ValueError("At least one output format is required.")

    unknown = sorted(set(formats) - SUPPORTED_FORMATS)
    if unknown:
        raise ValueError("Unsupported output format(s): " + ", ".join(unknown))

    deduped = []
    for item in formats:
        if item not in deduped:
            deduped.append(item)
    return tuple(deduped)


def is_supported_audio(path: Path) -> bool:
    return path.is_file() and path.suffix.lower().lstrip(".") in SUPPORTED_EXTENSIONS


def collect_input_files(input_path: Path, recursive: bool = False) -> List[Path]:
    if input_path.is_file():
        if not is_supported_audio(input_path):
            raise ValueError(f"Unsupported input file type: {input_path}")
        return [input_path]

    if not input_path.is_dir():
        raise ValueError(f"Input path does not exist: {input_path}")

    iterator: Iterable[Path]
    if recursive:
        iterator = input_path.rglob("*")
    else:
        iterator = input_path.iterdir()

    return sorted((path for path in iterator if is_supported_audio(path)), key=lambda path: str(path))


def plan_output_paths(
    source_path: Path,
    formats: Sequence[str],
    output_dir: Path = None,
    on_conflict: str = "skip",
) -> OutputPlan:
    if on_conflict not in {"skip", "overwrite", "rename"}:
        raise ValueError(f"Unsupported conflict policy: {on_conflict}")

    target_dir = output_dir if output_dir is not None else source_path.parent
    stem = source_path.stem
    paths = _paths_for(target_dir, stem, formats)
    has_conflict = any(path.exists() for path in paths.values())

    if not has_conflict or on_conflict == "overwrite":
        return OutputPlan(action="write", paths=paths)

    if on_conflict == "skip":
        return OutputPlan(
            action="skip",
            paths=paths,
            message="output file already exists",
        )

    index = 1
    while True:
        renamed_paths = _paths_for(target_dir, f"{stem}.{index}", formats)
        if not any(path.exists() for path in renamed_paths.values()):
            return OutputPlan(action="write", paths=renamed_paths)
        index += 1


def write_transcript(transcript: Transcript, paths: Dict[str, Path]) -> None:
    for path in paths.values():
        path.parent.mkdir(parents=True, exist_ok=True)

    txt_path = paths.get("txt")
    if txt_path is not None:
        txt_path.write_text(transcript.text + ("\n" if transcript.text else ""), encoding="utf-8")

    json_path = paths.get("json")
    if json_path is not None:
        json_path.write_text(
            json.dumps(transcript_to_dict(transcript), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )


def transcript_to_dict(transcript: Transcript) -> dict:
    return {
        "source_path": str(transcript.source_path),
        "model": transcript.model,
        "detected_language": transcript.detected_language,
        "language_probability": transcript.language_probability,
        "status": transcript.status,
        "segments": [
            {
                "start": segment.start,
                "end": segment.end,
                "text": segment.text,
            }
            for segment in transcript.segments
        ],
    }


def _paths_for(target_dir: Path, stem: str, formats: Sequence[str]) -> Dict[str, Path]:
    return {format_name: target_dir / f"{stem}.{format_name}" for format_name in formats}
