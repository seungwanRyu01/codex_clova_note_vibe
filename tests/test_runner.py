import tempfile
import unittest
from pathlib import Path

from stt_transcriber.models import Transcript, TranscriptSegment
from stt_transcriber.runner import run_transcription


class FakeTranscriber:
    model_name = "small"

    def __init__(self, failing_names=None):
        self.failing_names = set(failing_names or ())
        self.calls = []

    def transcribe(self, source_path, language=None):
        self.calls.append((source_path, language))
        if source_path.name in self.failing_names:
            raise RuntimeError("transcription failed")
        return Transcript(
            source_path=source_path,
            model=self.model_name,
            detected_language="ko",
            language_probability=0.99,
            segments=[
                TranscriptSegment(start=0.0, end=1.0, text="안녕하세요"),
                TranscriptSegment(start=1.0, end=2.0, text="테스트입니다"),
            ],
        )


def no_ffmpeg_check():
    return None


class RunnerTests(unittest.TestCase):
    def test_success_writes_txt_and_json(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            source = Path(tmpdir) / "meeting.m4a"
            source.write_bytes(b"audio")

            summary = run_transcription(
                input_path=source,
                transcriber=FakeTranscriber(),
                formats=("txt", "json"),
                ffmpeg_checker=no_ffmpeg_check,
            )

            self.assertEqual(summary.processed_count, 1)
            self.assertEqual((Path(tmpdir) / "meeting.txt").read_text(encoding="utf-8"), "안녕하세요\n테스트입니다\n")
            json_text = (Path(tmpdir) / "meeting.json").read_text(encoding="utf-8")
            self.assertIn('"detected_language": "ko"', json_text)
            self.assertIn('"segments"', json_text)

    def test_continue_failure_policy_keeps_processing_remaining_files(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            (root / "a.mp3").write_bytes(b"audio")
            (root / "b.mp3").write_bytes(b"audio")
            (root / "c.mp3").write_bytes(b"audio")
            transcriber = FakeTranscriber(failing_names={"b.mp3"})

            summary = run_transcription(
                input_path=root,
                transcriber=transcriber,
                formats=("txt",),
                fail_policy="continue",
                ffmpeg_checker=no_ffmpeg_check,
            )

            self.assertEqual(summary.processed_count, 2)
            self.assertEqual(summary.failed_count, 1)
            self.assertEqual([call[0].name for call in transcriber.calls], ["a.mp3", "b.mp3", "c.mp3"])

    def test_abort_failure_policy_stops_at_first_failure(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            (root / "a.mp3").write_bytes(b"audio")
            (root / "b.mp3").write_bytes(b"audio")
            (root / "c.mp3").write_bytes(b"audio")
            transcriber = FakeTranscriber(failing_names={"b.mp3"})

            summary = run_transcription(
                input_path=root,
                transcriber=transcriber,
                formats=("txt",),
                fail_policy="abort",
                ffmpeg_checker=no_ffmpeg_check,
            )

            self.assertEqual(summary.processed_count, 1)
            self.assertEqual(summary.failed_count, 1)
            self.assertEqual([call[0].name for call in transcriber.calls], ["a.mp3", "b.mp3"])

    def test_skip_conflict_does_not_call_transcriber(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            source = Path(tmpdir) / "meeting.m4a"
            source.write_bytes(b"audio")
            (Path(tmpdir) / "meeting.txt").write_text("existing", encoding="utf-8")
            transcriber = FakeTranscriber()

            summary = run_transcription(
                input_path=source,
                transcriber=transcriber,
                formats=("txt",),
                on_conflict="skip",
                ffmpeg_checker=no_ffmpeg_check,
            )

            self.assertEqual(summary.skipped_count, 1)
            self.assertEqual(transcriber.calls, [])


if __name__ == "__main__":
    unittest.main()
