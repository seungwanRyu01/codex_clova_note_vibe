# Local Whisper STT

음성 파일을 입력으로 받아 로컬 Whisper 모델로 텍스트를 생성하는 CLI/Web UI 도구입니다.

## 설치

Python 3.9 이상을 사용합니다.

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
```

이 도구는 실행 전에 `ffmpeg`를 확인합니다. macOS에서는 다음처럼 설치할 수 있습니다.

```bash
brew install ffmpeg
```

## 사용법

### CLI

단일 파일:

```bash
python -m stt_transcriber transcribe ./meeting.m4a
```

폴더의 1단계 파일:

```bash
python -m stt_transcriber transcribe ./audio
```

하위 폴더까지 재귀 처리:

```bash
python -m stt_transcriber transcribe ./audio --recursive
```

주요 옵션:

```bash
python -m stt_transcriber transcribe ./audio \
  --model small \
  --language auto \
  --formats txt,json \
  --on-conflict skip \
  --fail-policy continue
```

지원 입력 확장자는 `mp3`, `wav`, `m4a`, `mp4`, `webm`, `flac`, `ogg`입니다.

### Web UI

로컬 웹 서버를 실행합니다.

```bash
python -m stt_transcriber.web
```

브라우저에서 다음 주소를 엽니다.

```text
http://127.0.0.1:8000
```

Web UI에서는 단일 음성 파일을 업로드하고 모델과 언어를 선택할 수 있습니다. 언어 기본값은 `auto`이며, 진행률과 예상 완료 시간을 보면서 기다릴 수 있습니다. 결과는 화면에 표시되고 업로드한 파일명 기반의 `txt`, `json` 파일로 다운로드할 수 있습니다.

Web UI 업로드 제한은 500MB입니다. 업로드 원본과 전사 결과는 `web_data/` 아래에 저장되며 Git에는 포함되지 않습니다.

## 출력

기본 출력 위치는 입력 파일 옆입니다.

- `meeting.txt`: 전사 전문
- `meeting.json`: 원본 경로, 모델명, 감지 언어, 언어 확률, 상태, 세그먼트별 시간과 텍스트

`--output-dir transcripts`를 지정하면 결과를 해당 폴더에 모읍니다.

## 충돌 및 실패 정책

기본 충돌 정책은 `skip`입니다. 선택된 출력 파일 중 하나라도 이미 있으면 해당 입력 파일 전체를 건너뜁니다.

- `--on-conflict skip`: 기존 결과 보호
- `--on-conflict overwrite`: 기존 결과 덮어쓰기
- `--on-conflict rename`: `meeting.1.txt`, `meeting.1.json`처럼 새 이름 생성

기본 실패 정책은 `continue`입니다. 일부 파일이 실패해도 나머지 파일을 계속 처리하고 마지막에 실패 목록을 출력합니다.

## 수동 검증

의존성 설치와 `ffmpeg` 설치 후 실제 음성 파일로 다음을 확인합니다.

```bash
python -m stt_transcriber transcribe /path/to/sample.m4a
```

확인 항목:

- `.txt`에 전사 전문이 저장되는지 확인
- `.json`의 `detected_language`, `segments`가 채워지는지 확인
- 같은 명령을 다시 실행했을 때 기본 정책으로 파일이 건너뛰어지는지 확인
