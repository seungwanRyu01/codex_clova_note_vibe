import argparse
import html
import json
import re
import subprocess
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, Iterable, Optional

try:
    from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
    from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
except ImportError as exc:
    raise RuntimeError(
        "FastAPI web dependencies are not installed. Install dependencies with "
        "`python3 -m pip install -r requirements.txt`."
    ) from exc

from .engine import FasterWhisperTranscriber
from .files import SUPPORTED_EXTENSIONS, transcript_to_dict, write_transcript
from .models import TranscriptSegment
from .runner import ensure_ffmpeg_available

MAX_UPLOAD_BYTES = 500 * 1024 * 1024
DEFAULT_WEB_DATA_DIR = Path("web_data")

MODEL_OPTIONS = ("tiny", "base", "small", "medium", "large-v3")
UNSAFE_FILENAME_PATTERN = re.compile(r"[\\/:\0\r\n\t]+")


@dataclass
class WebJob:
    job_id: str
    filename: str
    model: str
    language: str
    upload_path: Path
    transcript_dir: Path
    size_bytes: int
    status: str = "queued"
    progress: float = 0.1
    eta_seconds: Optional[int] = None
    message: str = "전사 대기 중"
    detected_language: Optional[str] = None
    language_probability: Optional[float] = None
    text: str = ""
    downloads: Dict[str, str] = field(default_factory=dict)
    error: str = ""
    started_at: Optional[float] = None
    updated_at: float = field(default_factory=time.time)


def create_app(
    data_dir: Path = DEFAULT_WEB_DATA_DIR,
    transcriber_factory: Callable[[str], FasterWhisperTranscriber] = FasterWhisperTranscriber,
    ffmpeg_checker: Callable[[], None] = ensure_ffmpeg_available,
) -> FastAPI:
    app = FastAPI(title="Local Whisper STT Web UI")
    uploads_dir = data_dir / "uploads"
    transcripts_dir = data_dir / "transcripts"
    jobs: Dict[str, WebJob] = {}
    jobs_lock = threading.Lock()
    executor = ThreadPoolExecutor(max_workers=1)

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        return HTMLResponse(_render_index())

    @app.post("/api/transcribe")
    async def transcribe_upload(
        file: UploadFile = File(...),
        model: str = Form("small"),
        language: str = Form("auto"),
    ) -> JSONResponse:
        if model not in MODEL_OPTIONS:
            raise HTTPException(status_code=400, detail="Unsupported model.")

        original_name = file.filename or "audio"
        extension = Path(original_name).suffix.lower().lstrip(".")
        if extension not in SUPPORTED_EXTENSIONS:
            supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported file type. Supported extensions: {supported}.",
            )

        job_id = uuid.uuid4().hex
        safe_name = _safe_filename(original_name, extension)
        job_upload_dir = uploads_dir / job_id
        job_transcript_dir = transcripts_dir / job_id
        upload_path = job_upload_dir / safe_name

        try:
            saved_size = await _save_upload(file, upload_path, MAX_UPLOAD_BYTES)
        finally:
            await file.close()

        job = WebJob(
            job_id=job_id,
            filename=safe_name,
            model=model,
            language=language,
            upload_path=upload_path,
            transcript_dir=job_transcript_dir,
            size_bytes=saved_size,
            downloads={
                "txt": f"/download/{job_id}/txt",
                "json": f"/download/{job_id}/json",
            },
        )
        with jobs_lock:
            jobs[job_id] = job

        executor.submit(_run_transcription_job, job_id, jobs, jobs_lock, transcriber_factory, ffmpeg_checker)

        return JSONResponse(
            {
                "job_id": job_id,
                "status": job.status,
                "progress": job.progress,
                "eta_seconds": job.eta_seconds,
                "status_url": f"/api/jobs/{job_id}",
                "downloads": job.downloads,
            },
            status_code=202,
        )

    @app.get("/api/jobs/{job_id}")
    def job_status(job_id: str) -> JSONResponse:
        job = _get_job(job_id, jobs, jobs_lock)
        return JSONResponse(_job_to_dict(job))

    @app.get("/download/{job_id}/{format_name}")
    def download(job_id: str, format_name: str) -> FileResponse:
        if not _is_valid_job_id(job_id) or format_name not in {"txt", "json"}:
            raise HTTPException(status_code=404, detail="Transcript file not found.")

        job = _get_job(job_id, jobs, jobs_lock, raise_if_missing=False)
        if job is not None:
            path = job.transcript_dir / f"{Path(job.filename).stem}.{format_name}"
            if path.exists():
                return FileResponse(path, filename=path.name)

        job_dir = transcripts_dir / job_id
        matches = sorted(job_dir.glob(f"*.{format_name}"))
        if not matches:
            raise HTTPException(status_code=404, detail="Transcript file not found.")

        return FileResponse(matches[0], filename=matches[0].name)

    @app.exception_handler(HTTPException)
    async def http_exception_handler(request: Request, exc: HTTPException) -> JSONResponse:
        return JSONResponse({"detail": exc.detail}, status_code=exc.status_code)

    return app


app = create_app()


def main(argv: Optional[Iterable[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run the Local Whisper STT Web UI.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args(argv)

    try:
        import uvicorn
    except ImportError as exc:
        raise RuntimeError(
            "uvicorn is not installed. Install dependencies with "
            "`python3 -m pip install -r requirements.txt`."
        ) from exc

    uvicorn.run("stt_transcriber.web:app", host=args.host, port=args.port)
    return 0


def _run_transcription_job(
    job_id: str,
    jobs: Dict[str, WebJob],
    jobs_lock: threading.Lock,
    transcriber_factory: Callable[[str], FasterWhisperTranscriber],
    ffmpeg_checker: Callable[[], None],
) -> None:
    job = _get_job(job_id, jobs, jobs_lock)
    duration = _probe_duration_seconds(job.upload_path)

    try:
        _update_job(
            jobs,
            jobs_lock,
            job_id,
            status="transcribing",
            progress=0.12,
            message="ffmpeg 확인 중",
            started_at=time.time(),
        )
        ffmpeg_checker()
        transcriber = transcriber_factory(job.model)

        def progress_callback(segment: TranscriptSegment) -> None:
            if not duration or duration <= 0:
                progress = 0.35
            else:
                progress = 0.12 + min(segment.end / duration, 1.0) * 0.78
            _update_job(
                jobs,
                jobs_lock,
                job_id,
                progress=max(0.12, min(progress, 0.9)),
                eta_seconds=_estimate_eta_seconds(_get_job(job_id, jobs, jobs_lock).started_at, progress),
                message="전사 중",
            )

        transcript = transcriber.transcribe(
            job.upload_path,
            language=job.language,
            progress_callback=progress_callback,
        )
        output_paths = {
            "txt": job.transcript_dir / f"{Path(job.filename).stem}.txt",
            "json": job.transcript_dir / f"{Path(job.filename).stem}.json",
        }
        write_transcript(transcript, output_paths)
        _update_job(
            jobs,
            jobs_lock,
            job_id,
            status="completed",
            progress=1.0,
            eta_seconds=0,
            message="전사 완료",
            detected_language=transcript.detected_language,
            language_probability=transcript.language_probability,
            text=transcript.text,
            downloads={
                "txt": f"/download/{job_id}/txt",
                "json": f"/download/{job_id}/json",
            },
        )
    except Exception as exc:
        _update_job(
            jobs,
            jobs_lock,
            job_id,
            status="failed",
            progress=1.0,
            eta_seconds=0,
            message="전사 실패",
            error=str(exc),
        )


async def _save_upload(upload: UploadFile, target_path: Path, max_bytes: int) -> int:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    total = 0
    with target_path.open("wb") as target:
        while True:
            chunk = await upload.read(1024 * 1024)
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                target.close()
                target_path.unlink(missing_ok=True)
                raise HTTPException(status_code=413, detail="Uploaded file exceeds 500MB limit.")
            target.write(chunk)
    return total


def _safe_filename(filename: str, fallback_extension: str = "") -> str:
    name = Path(filename).name.strip() or "audio"
    name = UNSAFE_FILENAME_PATTERN.sub("_", name)
    name = name.strip(" .")
    if name in {"", ".", ".."}:
        suffix = f".{fallback_extension}" if fallback_extension else ""
        return f"audio{suffix}"
    return name


def _is_valid_job_id(job_id: str) -> bool:
    return bool(re.fullmatch(r"[a-f0-9]{32}", job_id))


def _get_job(
    job_id: str,
    jobs: Dict[str, WebJob],
    jobs_lock: threading.Lock,
    raise_if_missing: bool = True,
) -> Optional[WebJob]:
    if not _is_valid_job_id(job_id):
        if raise_if_missing:
            raise HTTPException(status_code=404, detail="Job not found.")
        return None

    with jobs_lock:
        job = jobs.get(job_id)
    if job is None and raise_if_missing:
        raise HTTPException(status_code=404, detail="Job not found.")
    return job


def _update_job(
    jobs: Dict[str, WebJob],
    jobs_lock: threading.Lock,
    job_id: str,
    **changes,
) -> None:
    with jobs_lock:
        job = jobs[job_id]
        for key, value in changes.items():
            setattr(job, key, value)
        job.updated_at = time.time()


def _job_to_dict(job: WebJob) -> dict:
    return {
        "job_id": job.job_id,
        "filename": job.filename,
        "size_bytes": job.size_bytes,
        "model": job.model,
        "language": job.language,
        "status": job.status,
        "progress": round(job.progress, 4),
        "eta_seconds": job.eta_seconds,
        "message": job.message,
        "detected_language": job.detected_language,
        "language_probability": job.language_probability,
        "text": job.text,
        "downloads": job.downloads,
        "error": job.error,
    }


def _estimate_eta_seconds(started_at: Optional[float], progress: float) -> Optional[int]:
    if started_at is None or progress <= 0.12 or progress >= 1:
        return None
    elapsed = max(time.time() - started_at, 0)
    remaining = elapsed * (1 - progress) / progress
    return max(int(remaining), 1)


def _probe_duration_seconds(path: Path) -> Optional[float]:
    try:
        result = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "json",
                str(path),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        payload = json.loads(result.stdout)
        duration = float(payload["format"]["duration"])
        return duration if duration > 0 else None
    except Exception:
        return None


def _render_index() -> str:
    supported = ",".join(f".{extension}" for extension in sorted(SUPPORTED_EXTENSIONS))
    options = "\n".join(
        f'<option value="{html.escape(model)}"{" selected" if model == "small" else ""}>{html.escape(model)}</option>'
        for model in MODEL_OPTIONS
    )
    return f"""<!doctype html>
<html lang="ko">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Local Whisper STT</title>
  <style>
    :root {{
      color-scheme: light;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      background: #f7f7f4;
      color: #202124;
    }}
    body {{
      margin: 0;
      min-height: 100vh;
    }}
    main {{
      width: min(920px, calc(100vw - 32px));
      margin: 0 auto;
      padding: 32px 0 48px;
    }}
    h1 {{
      margin: 0 0 8px;
      font-size: 28px;
      font-weight: 700;
      letter-spacing: 0;
    }}
    .subtitle {{
      margin: 0 0 24px;
      color: #5f6368;
      line-height: 1.5;
    }}
    form, .result {{
      background: #ffffff;
      border: 1px solid #dadce0;
      border-radius: 8px;
      padding: 20px;
    }}
    form {{
      display: grid;
      gap: 16px;
    }}
    label {{
      display: grid;
      gap: 8px;
      font-weight: 600;
    }}
    input, select, button {{
      font: inherit;
    }}
    input[type="file"], input[type="text"], select {{
      border: 1px solid #c6c8cc;
      border-radius: 6px;
      padding: 10px 12px;
      background: #fff;
    }}
    .controls {{
      display: grid;
      grid-template-columns: minmax(0, 1fr) minmax(0, 1fr);
      gap: 14px;
    }}
    button {{
      width: fit-content;
      min-width: 132px;
      border: 0;
      border-radius: 6px;
      padding: 10px 16px;
      background: #1a73e8;
      color: #fff;
      font-weight: 700;
      cursor: pointer;
    }}
    button:disabled {{
      background: #9aa0a6;
      cursor: wait;
    }}
    .progress {{
      display: none;
      background: #ffffff;
      border: 1px solid #dadce0;
      border-radius: 8px;
      margin-top: 20px;
      padding: 20px;
    }}
    .progress-track {{
      height: 14px;
      overflow: hidden;
      border-radius: 999px;
      background: #e8eaed;
    }}
    .progress-bar {{
      width: 0%;
      height: 100%;
      background: #1a73e8;
      transition: width 250ms ease;
    }}
    .progress-meta {{
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      gap: 10px;
      margin-top: 10px;
      color: #5f6368;
      font-size: 14px;
    }}
    .result {{
      margin-top: 20px;
      display: none;
    }}
    .meta {{
      display: flex;
      flex-wrap: wrap;
      gap: 10px;
      margin-bottom: 14px;
      color: #5f6368;
      font-size: 14px;
    }}
    .downloads {{
      display: flex;
      gap: 10px;
      margin: 14px 0;
    }}
    .downloads a {{
      color: #1a73e8;
      font-weight: 700;
      text-decoration: none;
    }}
    pre {{
      margin: 0;
      white-space: pre-wrap;
      word-break: break-word;
      line-height: 1.55;
      background: #f1f3f4;
      border-radius: 6px;
      padding: 14px;
      max-height: 460px;
      overflow: auto;
    }}
    .error {{
      margin-top: 12px;
      color: #b3261e;
      font-weight: 600;
      min-height: 24px;
    }}
    @media (max-width: 640px) {{
      main {{
        width: min(100vw - 24px, 920px);
        padding-top: 20px;
      }}
      .controls {{
        grid-template-columns: 1fr;
      }}
      button {{
        width: 100%;
      }}
    }}
  </style>
</head>
<body>
  <main>
    <h1>Local Whisper STT</h1>
    <p class="subtitle">음성 파일을 업로드하면 로컬 Whisper 모델로 텍스트를 생성합니다.</p>
    <form id="transcribe-form">
      <label>
        음성 파일
        <input id="file" name="file" type="file" accept="{html.escape(supported)}" required>
      </label>
      <div class="controls">
        <label>
          모델
          <select id="model" name="model">
            {options}
          </select>
        </label>
        <label>
          언어
          <input id="language" name="language" type="text" value="auto">
        </label>
      </div>
      <button id="submit" type="submit">전사 시작</button>
      <div id="error" class="error" role="alert"></div>
    </form>
    <section id="progress" class="progress" aria-live="polite">
      <div class="progress-track">
        <div id="progress-bar" class="progress-bar"></div>
      </div>
      <div class="progress-meta">
        <span id="progress-label">대기 중</span>
        <span id="eta-label">예상 완료 시간: 계산 중</span>
      </div>
    </section>
    <section id="result" class="result" aria-live="polite">
      <div id="meta" class="meta"></div>
      <div class="downloads">
        <a id="txt-download" href="#">TXT 다운로드</a>
        <a id="json-download" href="#">JSON 다운로드</a>
      </div>
      <pre id="transcript"></pre>
    </section>
  </main>
  <script>
    const form = document.getElementById("transcribe-form");
    const button = document.getElementById("submit");
    const error = document.getElementById("error");
    const result = document.getElementById("result");
    const progress = document.getElementById("progress");
    const progressBar = document.getElementById("progress-bar");
    const progressLabel = document.getElementById("progress-label");
    const etaLabel = document.getElementById("eta-label");
    const meta = document.getElementById("meta");
    const transcript = document.getElementById("transcript");
    const txtDownload = document.getElementById("txt-download");
    const jsonDownload = document.getElementById("json-download");
    let pollTimer = null;

    form.addEventListener("submit", (event) => {{
      event.preventDefault();
      clearPoll();
      error.textContent = "";
      result.style.display = "none";
      progress.style.display = "block";
      setProgress(0, "업로드 준비 중", null);
      button.disabled = true;
      button.textContent = "전사 중...";

      const request = new XMLHttpRequest();
      request.open("POST", "/api/transcribe");
      request.upload.addEventListener("progress", (event) => {{
        if (event.lengthComputable) {{
          const uploadProgress = Math.min((event.loaded / event.total) * 0.1, 0.1);
          setProgress(uploadProgress, "업로드 중", null);
        }}
      }});
      request.addEventListener("load", () => {{
        const payload = JSON.parse(request.responseText || "{{}}");
        if (request.status < 200 || request.status >= 300) {{
          finishWithError(payload.detail || "업로드에 실패했습니다.");
          return;
        }}
        setProgress(payload.progress || 0.1, "전사 대기 중", payload.eta_seconds);
        pollJob(payload.status_url);
      }});
      request.addEventListener("error", () => finishWithError("서버에 연결할 수 없습니다."));
      request.send(new FormData(form));
    }});

    async function pollJob(statusUrl) {{
      try {{
        const response = await fetch(statusUrl);
        const payload = await response.json();
        if (!response.ok) {{
          throw new Error(payload.detail || "작업 상태를 확인할 수 없습니다.");
        }}
        setProgress(payload.progress || 0, payload.message || payload.status, payload.eta_seconds);
        if (payload.status === "completed") {{
          renderResult(payload);
          resetButton();
          clearPoll();
          return;
        }}
        if (payload.status === "failed") {{
          finishWithError(payload.error || "전사에 실패했습니다.");
          return;
        }}
        pollTimer = window.setTimeout(() => pollJob(statusUrl), 1000);
      }} catch (err) {{
        finishWithError(err.message);
      }}
    }}

    function setProgress(value, label, etaSeconds) {{
      const percent = Math.max(0, Math.min(value || 0, 1));
      progressBar.style.width = `${{Math.round(percent * 100)}}%`;
      progressLabel.textContent = `${{label}} · ${{Math.round(percent * 100)}}%`;
      etaLabel.textContent = `예상 완료 시간: ${{formatEta(etaSeconds)}}`;
    }}

    function formatEta(seconds) {{
      if (seconds == null) {{
        return "계산 중";
      }}
      if (seconds <= 0) {{
        return "완료";
      }}
      const minutes = Math.floor(seconds / 60);
      const rest = seconds % 60;
      if (minutes <= 0) {{
        return `${{rest}}초`;
      }}
      return `${{minutes}}분 ${{rest}}초`;
    }}

    function renderResult(payload) {{
      const probability = payload.language_probability == null
        ? "-"
        : Number(payload.language_probability).toFixed(3);
      meta.textContent = `파일: ${{payload.filename}} · 모델: ${{payload.model}} · 언어: ${{payload.detected_language || "-"}} · 확률: ${{probability}}`;
      transcript.textContent = payload.text || "";
      txtDownload.href = payload.downloads.txt;
      jsonDownload.href = payload.downloads.json;
      result.style.display = "block";
    }}

    function finishWithError(message) {{
      clearPoll();
      error.textContent = message;
      setProgress(1, "오류", 0);
      resetButton();
    }}

    function resetButton() {{
      button.disabled = false;
      button.textContent = "전사 시작";
    }}

    function clearPoll() {{
      if (pollTimer !== null) {{
        window.clearTimeout(pollTimer);
        pollTimer = null;
      }}
    }}
  </script>
</body>
</html>"""


if __name__ == "__main__":
    raise SystemExit(main())
