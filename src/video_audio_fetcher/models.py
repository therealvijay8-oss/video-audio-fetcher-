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


class WhisperModelSize(str, Enum):
    """Supported faster-whisper model sizes."""

    TINY = "tiny"
    BASE = "base"
    SMALL = "small"
    MEDIUM = "medium"
    LARGE_V3 = "large-v3"


class TranscriptSegment(BaseModel):
    """A single timestamped segment of transcribed speech."""

    start: float
    end: float
    text: str


class TranscribeRequest(BaseModel):
    """Request payload for transcribing a video URL to text."""

    url: str = Field(..., min_length=1, description="Video URL to transcribe.")
    model_size: WhisperModelSize = Field(
        default=WhisperModelSize.BASE,
        description="Whisper model size.",
    )
    language: Optional[str] = Field(
        default=None,
        max_length=16,
        description="Optional ISO-639-1 language code (e.g. en, hi, mr). Auto-detected if omitted.",
    )


class TranscriptResult(BaseModel):
    """Result returned after video audio transcription completes."""

    title: str
    platform: Platform
    language: str
    language_probability: float
    text: str
    segments: list[TranscriptSegment]
    duration: Optional[float] = None
    uploader: Optional[str] = None
    transcript_file_path: Optional[Path] = None
    transcript_filename: Optional[str] = None
