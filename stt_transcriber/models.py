from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional


@dataclass(frozen=True)
class TranscriptSegment:
    start: float
    end: float
    text: str


@dataclass(frozen=True)
class Transcript:
    source_path: Path
    model: str
    detected_language: Optional[str]
    language_probability: Optional[float]
    segments: List[TranscriptSegment]
    status: str = "success"

    @property
    def text(self) -> str:
        return "\n".join(segment.text.strip() for segment in self.segments if segment.text.strip())


@dataclass(frozen=True)
class FileOutcome:
    source_path: Path
    status: str
    outputs: Dict[str, Path] = field(default_factory=dict)
    message: str = ""


@dataclass(frozen=True)
class RunSummary:
    outcomes: List[FileOutcome]

    @property
    def processed_count(self) -> int:
        return sum(1 for outcome in self.outcomes if outcome.status == "processed")

    @property
    def skipped_count(self) -> int:
        return sum(1 for outcome in self.outcomes if outcome.status == "skipped")

    @property
    def failed_count(self) -> int:
        return sum(1 for outcome in self.outcomes if outcome.status == "failed")
