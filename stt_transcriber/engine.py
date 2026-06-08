from pathlib import Path
from typing import Callable, Optional

from .models import Transcript, TranscriptSegment


class FasterWhisperTranscriber:
    def __init__(self, model: str = "small") -> None:
        self.model_name = model
        self._model = None

    def transcribe(
        self,
        source_path: Path,
        language: Optional[str] = None,
        progress_callback: Optional[Callable[[TranscriptSegment], None]] = None,
    ) -> Transcript:
        model = self._get_model()
        language_arg = None if language in (None, "", "auto") else language
        segments_iter, info = model.transcribe(str(source_path), language=language_arg)
        segments = []
        for segment in segments_iter:
            transcript_segment = TranscriptSegment(
                start=segment.start,
                end=segment.end,
                text=segment.text,
            )
            segments.append(transcript_segment)
            if progress_callback is not None:
                progress_callback(transcript_segment)

        return Transcript(
            source_path=source_path,
            model=self.model_name,
            detected_language=getattr(info, "language", None),
            language_probability=getattr(info, "language_probability", None),
            segments=segments,
        )

    def _get_model(self):
        if self._model is None:
            try:
                from faster_whisper import WhisperModel
            except ImportError as exc:
                raise RuntimeError(
                    "faster-whisper is not installed. Install dependencies with "
                    "`python3 -m pip install -r requirements.txt`."
                ) from exc

            self._model = WhisperModel(self.model_name)
        return self._model
