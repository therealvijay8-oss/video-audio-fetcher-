# Video Audio Fetcher

Extract high-quality audio from **YouTube**, **Instagram** (Reels/Posts), **Facebook** (Videos/Reels), and 1,000+ other video platforms supported by `yt-dlp`.

Includes both a **CLI** (`vaf`) and a **FastAPI Web UI**.

## Prerequisites

- Python 3.10+
- [`ffmpeg`](https://ffmpeg.org/) installed and available on your `PATH`

## Installation

```bash
pip install -e .
```

For development and running tests:

```bash
pip install -e ".[dev]"
```

## Usage

### 1. CLI

Fetch audio (defaults to `mp3` at `192` kbps into `./downloads`):

```bash
vaf fetch "https://www.youtube.com/watch?v=dQw4w9WgXcQ"
```

Choose format (`mp3`, `wav`, `m4a`, `flac`, `aac`, `opus`), quality, and output directory:

```bash
vaf fetch "https://www.instagram.com/reel/EXAMPLE/" --format wav --output ./my_audio
```

Inspect video metadata without downloading:

```bash
vaf info "https://www.facebook.com/watch/?v=EXAMPLE"
```

Transcribe any video's audio to text (powered locally by `faster-whisper`, auto-detects language including English, Hindi, Marathi, etc.):

```bash
vaf transcribe "https://www.instagram.com/reel/EXAMPLE/" --model base --output ./downloads
```

For private/age-restricted Instagram or Facebook videos, pass browser cookies:

```bash
vaf fetch "https://www.instagram.com/reel/EXAMPLE/" --cookies-from-browser chrome
```

### 2. Web UI & REST API

Start the FastAPI server:

```bash
vaf serve --host 127.0.0.1 --port 8000
```

Then open [http://127.0.0.1:8000](http://127.0.0.1:8000) in your browser.

#### API Endpoints

- `GET /health` — Check server and `ffmpeg` availability
- `POST /api/info` — Inspect video metadata (`{"url": "..."}`)
- `POST /api/fetch` — Extract audio (`{"url": "...", "audio_format": "mp3", "quality": "192"}`)
- `POST /api/transcribe` — Transcribe video audio to text (`{"url": "...", "model_size": "base", "language": null}`)
- `GET /api/download/{filename}` — Download extracted audio or `.txt` transcript file

## Running Tests

```bash
pytest
```
