"""Data models and enums for Video Audio Fetcher."""

from enum import Enum
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, Field


class AudioFormat(str, Enum):
    """Supported output audio formats."""

    MP3 = "mp3"
    WAV = "wav"
    M4A = "m4a"
    FLAC = "flac"
    AAC = "aac"
    OPUS = "opus"


class Platform(str, Enum):
    """Recognized video platforms."""

    YOUTUBE = "youtube"
    INSTAGRAM = "instagram"
    FACEBOOK = "facebook"
    OTHER = "other"


class VideoMetadata(BaseModel):
    """Metadata extracted from a video URL without downloading."""

    title: str
    url: str
    platform: Platform
    duration: Optional[float] = None
    uploader: Optional[str] = None
    thumbnail: Optional[str] = None


class FetchRequest(BaseModel):
    """Request payload for fetching audio from a video URL."""

    url: str = Field(..., min_length=1, description="Video URL to extract audio from.")
    audio_format: AudioFormat = Field(
        default=AudioFormat.MP3,
        description="Target audio format.",
    )
    quality: str = Field(
        default="192",
        pattern=r"^(64|96|128|192|256|320)$",
        description="Preferred audio bitrate in kbps (for lossy formats).",
    )
    cookies_from_browser: Optional[str] = Field(
        default=None,
        description="Optional browser name for cookies (e.g. chrome, edge, firefox).",
    )


class FetchResult(BaseModel):
    """Result returned after audio extraction completes."""

    title: str
    platform: Platform
    audio_format: AudioFormat
    file_path: Path
    filename: str
    file_size_bytes: int
    duration: Optional[float] = None
    uploader: Optional[str] = None
