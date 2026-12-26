"""FastAPI backend and Web UI for Video Audio Fetcher."""

import logging
import os
from pathlib import Path
from typing import Optional
from urllib.parse import quote

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel, Field

from video_audio_fetcher.extractor import (
    DependencyError,
    ExtractionError,
    InvalidURLError,
    fetch_audio,
    inspect_video,
    is_ffmpeg_available,
)
from video_audio_fetcher.models import FetchRequest, Platform, VideoMetadata

logger = logging.getLogger(__name__)
STATIC_DIR = Path(__file__).parent / "static"


def get_downloads_dir() -> Path:
    """Return the configured downloads directory."""
    return Path(os.getenv("VAF_DOWNLOADS_DIR", "downloads")).resolve()


class InspectRequest(BaseModel):
    """Request body for video inspection."""

    url: str = Field(..., min_length=1)


class FetchAPIResponse(BaseModel):
    """Response payload for a completed audio extraction."""

    title: str
    platform: Platform
    audio_format: str
    filename: str
    file_size_bytes: int
    duration: Optional[float] = None
    uploader: Optional[str] = None
    download_url: str


app = FastAPI(
    title="Video Audio Fetcher",
    description="Extract audio from YouTube, Instagram, Facebook, and other video URLs.",
    version="0.1.0",
)


def _handle_extractor_error(exc: Exception) -> HTTPException:
    """Map domain exceptions to sanitized HTTP status codes."""
    if isinstance(exc, InvalidURLError):
        return HTTPException(status_code=400, detail=str(exc))
    if isinstance(exc, DependencyError):
        logger.error("Dependency error: %s", exc)
        return HTTPException(status_code=503, detail="Audio processing dependency unavailable.")
    if isinstance(exc, ExtractionError):
        logger.warning("Extraction error: %s", exc)
        return HTTPException(status_code=422, detail="Unable to extract audio from the provided URL.")
    logger.exception("Unhandled extractor error")
    return HTTPException(status_code=500, detail="Internal server error.")


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    """Serve the single-page Web UI."""
    html_file = STATIC_DIR / "index.html"
    if not html_file.exists():
        raise HTTPException(status_code=404, detail="Web UI template not found.")
    return HTMLResponse(content=html_file.read_text(encoding="utf-8"))


@app.get("/health")
def health() -> dict[str, object]:
    """Return service health and ffmpeg availability."""
    return {
        "status": "ok",
        "ffmpeg_available": is_ffmpeg_available(),
    }


@app.post("/api/info", response_model=VideoMetadata)
def api_info(payload: InspectRequest) -> VideoMetadata:
    """Inspect video metadata without downloading."""
    try:
        return inspect_video(url=payload.url)
    except Exception as exc:
        raise _handle_extractor_error(exc) from exc


@app.post("/api/fetch", response_model=FetchAPIResponse)
def api_fetch(payload: FetchRequest) -> FetchAPIResponse:
    """Download video and extract audio into the requested format."""
    downloads_dir = get_downloads_dir()
    try:
        result = fetch_audio(
            url=payload.url,
            output_dir=downloads_dir,
            audio_format=payload.audio_format,
            quality=payload.quality,
        )
    except Exception as exc:
        raise _handle_extractor_error(exc) from exc

    return FetchAPIResponse(
        title=result.title,
        platform=result.platform,
        audio_format=result.audio_format.value,
        filename=result.filename,
        file_size_bytes=result.file_size_bytes,
        duration=result.duration,
        uploader=result.uploader,
        download_url=f"/api/download/{quote(result.filename, safe='')}",
    )


@app.get("/api/download/{filename}")
def api_download(filename: str) -> FileResponse:
    """Download an extracted audio file safely."""
    if (
        not filename
        or filename in {".", ".."}
        or any(ch in filename for ch in ("/", "\\", "\x00", ":"))
    ):
        raise HTTPException(status_code=400, detail="Invalid filename.")

    downloads_dir = get_downloads_dir()
    try:
        target = (downloads_dir / filename).resolve()
    except (ValueError, OSError) as exc:
        raise HTTPException(status_code=400, detail="Invalid filename.") from exc

    if target.parent != downloads_dir or not target.is_file():
        raise HTTPException(status_code=404, detail="Audio file not found.")

    return FileResponse(
        path=target,
        filename=target.name,
        media_type="application/octet-stream",
    )
