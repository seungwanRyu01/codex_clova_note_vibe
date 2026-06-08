import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from fastapi.testclient import TestClient

import stt_transcriber.web as web
from stt_transcriber.models import Transcript, TranscriptSegment


class FakeTranscriber:
    model_name = "small"

    def __init__(self, model="small"):
        self.model_name = model

    def transcribe(self, source_path, language=None, progress_callback=None):
        if progress_callback is not None:
            progress_callback(TranscriptSegment(start=0.0, end=1.2, text="안녕하세요"))
        return Transcript(
            source_path=Path(source_path),
            model=self.model_name,
            detected_language="ko" if language == "auto" else language,
            language_probability=0.98,
            segments=[
                TranscriptSegment(start=0.0, end=1.2, text="안녕하세요"),
                TranscriptSegment(start=1.2, end=2.4, text="웹 테스트입니다"),
            ],
        )


def no_ffmpeg_check():
    return None


def wait_for_completion(client, status_url, timeout=2.0):
    deadline = time.time() + timeout
    payload = None
    while time.time() < deadline:
        response = client.get(status_url)
        assert response.status_code == 200
        payload = response.json()
        if payload["status"] in {"completed", "failed"}:
            return payload
        time.sleep(0.01)
    raise AssertionError(f"job did not finish: {payload}")


class WebAppTests(unittest.TestCase):
    def make_client(self, data_dir):
        app = web.create_app(
            data_dir=Path(data_dir),
            transcriber_factory=FakeTranscriber,
            ffmpeg_checker=no_ffmpeg_check,
        )
        return TestClient(app)

    def test_home_page_returns_html(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            client = self.make_client(tmpdir)

            response = client.get("/")

            self.assertEqual(response.status_code, 200)
            self.assertIn("Local Whisper STT", response.text)
            self.assertIn("전사 시작", response.text)

    def test_unsupported_extension_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            client = self.make_client(tmpdir)

            response = client.post(
                "/api/transcribe",
                files={"file": ("notes.txt", b"not audio", "text/plain")},
                data={"model": "small", "language": "auto"},
            )

            self.assertEqual(response.status_code, 400)
            self.assertIn("Unsupported file type", response.json()["detail"])

    def test_oversized_upload_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmpdir, mock.patch.object(web, "MAX_UPLOAD_BYTES", 3):
            client = self.make_client(tmpdir)

            response = client.post(
                "/api/transcribe",
                files={"file": ("sample.wav", b"audio", "audio/wav")},
                data={"model": "small", "language": "auto"},
            )

            self.assertEqual(response.status_code, 413)
            self.assertIn("500MB", response.json()["detail"])

    def test_upload_success_creates_outputs_and_download_urls(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            client = self.make_client(tmpdir)

            response = client.post(
                "/api/transcribe",
                files={"file": ("sample.wav", b"audio", "audio/wav")},
                data={"model": "small", "language": "auto"},
            )

            self.assertEqual(response.status_code, 202)
            created = response.json()
            self.assertIn(created["status"], {"queued", "transcribing", "completed"})
            self.assertIn("/api/jobs/", created["status_url"])

            payload = wait_for_completion(client, created["status_url"])
            self.assertEqual(payload["status"], "completed")
            self.assertEqual(payload["filename"], "sample.wav")
            self.assertEqual(payload["detected_language"], "ko")
            self.assertEqual(payload["text"], "안녕하세요\n웹 테스트입니다")
            self.assertEqual(payload["progress"], 1.0)
            self.assertEqual(payload["eta_seconds"], 0)
            self.assertIn("/download/", payload["downloads"]["txt"])
            self.assertIn("/download/", payload["downloads"]["json"])

            txt_response = client.get(payload["downloads"]["txt"])
            self.assertEqual(txt_response.status_code, 200)
            self.assertEqual(txt_response.text, "안녕하세요\n웹 테스트입니다\n")

            json_response = client.get(payload["downloads"]["json"])
            self.assertEqual(json_response.status_code, 200)
            json_payload = json.loads(json_response.text)
            self.assertEqual(json_payload["model"], "small")
            self.assertEqual(json_payload["detected_language"], "ko")

    def test_upload_preserves_original_filename_for_outputs(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            client = self.make_client(tmpdir)

            response = client.post(
                "/api/transcribe",
                files={"file": ("강의 샘플.wav", b"audio", "audio/wav")},
                data={"model": "small", "language": "auto"},
            )

            self.assertEqual(response.status_code, 202)
            payload = wait_for_completion(client, response.json()["status_url"])
            self.assertEqual(payload["filename"], "강의 샘플.wav")
            output_path = Path(tmpdir) / "transcripts" / payload["job_id"] / "강의 샘플.txt"
            self.assertTrue(output_path.exists())

            txt_response = client.get(payload["downloads"]["txt"])
            self.assertEqual(txt_response.status_code, 200)

    def test_missing_download_returns_404(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            client = self.make_client(tmpdir)

            response = client.get("/download/00000000000000000000000000000000/txt")

            self.assertEqual(response.status_code, 404)


if __name__ == "__main__":
    unittest.main()
