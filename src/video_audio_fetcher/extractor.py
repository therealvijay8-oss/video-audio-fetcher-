"""Core audio extraction logic powered by yt-dlp and ffmpeg."""

from pathlib import Path
import shutil
from typing import Any, Callable, Optional
from urllib.parse import urlparse

import yt_dlp

from video_audio_fetcher.models import AudioFormat, Platform, VideoMetadata, FetchResult

_PLATFORM_DOMAINS: dict[Platform, tuple[str, ...]] = {
    Platform.YOUTUBE: ("youtube.com", "youtu.be", "youtube-nocookie.com"),
    Platform.INSTAGRAM: ("instagram.com", "instagr.am"),
    Platform.FACEBOOK: ("facebook.com", "fb.watch", "fb.com"),
}


class AudioFetcherError(Exception):
    """Base exception for audio fetcher failures."""


class InvalidURLError(AudioFetcherError):
    """Raised when the provided URL is malformed or unsupported."""


class DependencyError(AudioFetcherError):
    """Raised when a required external dependency (like ffmpeg) is missing."""


class ExtractionError(AudioFetcherError):
    """Raised when yt-dlp fails to inspect or extract audio."""


def validate_url(url: str) -> str:
    """Validate that the input is a well-formed HTTP(S) URL."""
    cleaned = url.strip()
    if not cleaned:
        raise InvalidURLError("URL must not be empty.")

    parsed = urlparse(cleaned)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise InvalidURLError(
            f"Invalid URL '{cleaned}'. Provide a valid http:// or https:// video URL."
        )
    return cleaned


def detect_platform(url: str) -> Platform:
    """Identify the video platform from the URL hostname."""
    hostname = (urlparse(url).hostname or "").lower()
    for platform, domains in _PLATFORM_DOMAINS.items():
        if any(hostname == d or hostname.endswith(f".{d}") for d in domains):
            return platform
    return Platform.OTHER


def is_ffmpeg_available() -> bool:
    """Return True if ffmpeg is available on PATH."""
    return shutil.which("ffmpeg") is not None


def _build_base_opts(cookies_from_browser: Optional[str] = None) -> dict[str, Any]:
    """Build shared yt-dlp options."""
    opts: dict[str, Any] = {
        "quiet": True,
        "no_warnings": True,
        "noplaylist": True,
    }
    if cookies_from_browser:
        opts["cookiesfrombrowser"] = (cookies_from_browser.strip().lower(),)
    return opts


def inspect_video(
    url: str,
    cookies_from_browser: Optional[str] = None,
) -> VideoMetadata:
    """Fetch metadata for a video URL without downloading media."""
    cleaned_url = validate_url(url)
    platform = detect_platform(cleaned_url)
    opts = _build_base_opts(cookies_from_browser)
    opts["skip_download"] = True

    try:
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(cleaned_url, download=False)
    except yt_dlp.utils.DownloadError as exc:
        raise ExtractionError(f"Failed to inspect video: {exc}") from exc
    except Exception as exc:  # pragma: no cover - defensive fallback
        raise ExtractionError(f"Unexpected error inspecting video: {exc}") from exc

    if not info:
        raise ExtractionError("No metadata returned for the provided URL.")

    return VideoMetadata(
        title=info.get("title") or "Untitled",
        url=cleaned_url,
        platform=platform,
        duration=info.get("duration"),
        uploader=info.get("uploader") or info.get("channel"),
        thumbnail=info.get("thumbnail"),
    )


def _resolve_extracted_file(
    ydl: yt_dlp.YoutubeDL,
    info: dict[str, Any],
    output_dir: Path,
    audio_format: AudioFormat,
) -> Path:
    """Resolve the final extracted audio file path after postprocessing."""
    requested = info.get("requested_downloads") or []
    for item in requested:
        filepath = item.get("filepath")
        if filepath and Path(filepath).exists():
            return Path(filepath)

    prepared = Path(ydl.prepare_filename(info))
    candidate = prepared.with_suffix(f".{audio_format.value}")
    if candidate.exists():
        return candidate

    matches = sorted(
        output_dir.glob(f"*.{audio_format.value}"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if matches:
        return matches[0]

    raise ExtractionError("Audio extraction finished, but output file was not found.")


def fetch_audio(
    url: str,
    output_dir: Path | str = Path("downloads"),
    audio_format: AudioFormat = AudioFormat.MP3,
    quality: str = "192",
    cookies_from_browser: Optional[str] = None,
    progress_callback: Optional[Callable[[dict[str, Any]], None]] = None,
) -> FetchResult:
    """Download a video and extract its audio track into the target format."""
    cleaned_url = validate_url(url)
    if not is_ffmpeg_available():
        raise DependencyError(
            "ffmpeg is required for audio extraction but was not found on PATH."
        )

    target_dir = Path(output_dir).resolve()
    target_dir.mkdir(parents=True, exist_ok=True)
    platform = detect_platform(cleaned_url)

    opts = _build_base_opts(cookies_from_browser)
    opts.update(
        {
            "format": "bestaudio/best",
            "outtmpl": str(target_dir / "%(title).80B [%(id)s].%(ext)s"),
            "restrictfilenames": True,
            "postprocessors": [
                {
                    "key": "FFmpegExtractAudio",
                    "preferredcodec": audio_format.value,
                    "preferredquality": quality,
                }
            ],
        }
    )
    if progress_callback is not None:
        opts["progress_hooks"] = [progress_callback]

    try:
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(cleaned_url, download=True)
            if not info:
                raise ExtractionError("No media information returned by yt-dlp.")
            audio_path = _resolve_extracted_file(ydl, info, target_dir, audio_format)
    except AudioFetcherError:
        raise
    except yt_dlp.utils.DownloadError as exc:
        raise ExtractionError(f"Failed to download/extract audio: {exc}") from exc
    except Exception as exc:  # pragma: no cover - defensive fallback
        raise ExtractionError(f"Unexpected error extracting audio: {exc}") from exc

    return FetchResult(
        title=info.get("title") or audio_path.stem,
        platform=platform,
        audio_format=audio_format,
        file_path=audio_path,
        filename=audio_path.name,
        file_size_bytes=audio_path.stat().st_size,
        duration=info.get("duration"),
        uploader=info.get("uploader") or info.get("channel"),
    )
