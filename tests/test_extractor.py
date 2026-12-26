"""Unit tests for core audio extraction logic."""

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from video_audio_fetcher.extractor import (
    DependencyError,
    ExtractionError,
    InvalidURLError,
    detect_platform,
    fetch_audio,
    inspect_video,
    validate_url,
)
from video_audio_fetcher.models import AudioFormat, Platform


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("https://www.youtube.com/watch?v=abc", Platform.YOUTUBE),
        ("https://youtu.be/abc", Platform.YOUTUBE),
        ("https://www.instagram.com/reel/xyz/", Platform.INSTAGRAM),
        ("https://www.facebook.com/watch/?v=123", Platform.FACEBOOK),
        ("https://fb.watch/xyz/", Platform.FACEBOOK),
        ("https://vimeo.com/12345", Platform.OTHER),
    ],
)
def test_detect_platform(url: str, expected: Platform) -> None:
    assert detect_platform(url) == expected


@pytest.mark.parametrize("bad_url", ["", "   ", "not-a-url", "ftp://example.com/file"])
def test_validate_url_rejects_invalid(bad_url: str) -> None:
    with pytest.raises(InvalidURLError):
        validate_url(bad_url)


def test_validate_url_strips_whitespace() -> None:
    assert validate_url("  https://youtu.be/abc  ") == "https://youtu.be/abc"


def test_inspect_video_returns_metadata() -> None:
    mock_ydl = MagicMock()
    mock_ydl.extract_info.return_value = {
        "title": "Sample Video",
        "duration": 42.5,
        "uploader": "Creator",
        "thumbnail": "https://img.example.com/thumb.jpg",
    }
    mock_cm = MagicMock()
    mock_cm.__enter__.return_value = mock_ydl

    with patch("video_audio_fetcher.extractor.yt_dlp.YoutubeDL", return_value=mock_cm):
        meta = inspect_video("https://www.instagram.com/reel/test/")

    assert meta.title == "Sample Video"
    assert meta.platform == Platform.INSTAGRAM
    assert meta.duration == 42.5
    assert meta.uploader == "Creator"


def test_fetch_audio_requires_ffmpeg(tmp_path: Path) -> None:
    with patch("video_audio_fetcher.extractor.is_ffmpeg_available", return_value=False):
        with pytest.raises(DependencyError):
            fetch_audio("https://youtu.be/abc", output_dir=tmp_path)


def test_fetch_audio_extracts_file(tmp_path: Path) -> None:
    output_file = tmp_path / "Sample_Video_abc.mp3"
    output_file.write_bytes(b"fake-mp3-data")

    mock_ydl = MagicMock()
    mock_ydl.extract_info.return_value = {
        "title": "Sample Video",
        "duration": 10.0,
        "uploader": "Channel",
        "requested_downloads": [{"filepath": str(output_file)}],
    }
    mock_cm = MagicMock()
    mock_cm.__enter__.return_value = mock_ydl

    with (
        patch("video_audio_fetcher.extractor.is_ffmpeg_available", return_value=True),
        patch("video_audio_fetcher.extractor.yt_dlp.YoutubeDL", return_value=mock_cm),
    ):
        result = fetch_audio(
            url="https://www.youtube.com/watch?v=abc",
            output_dir=tmp_path,
            audio_format=AudioFormat.MP3,
        )

    assert result.title == "Sample Video"
    assert result.platform == Platform.YOUTUBE
    assert result.audio_format == AudioFormat.MP3
    assert result.file_path == output_file
    assert result.file_size_bytes == len(b"fake-mp3-data")


def test_fetch_audio_raises_when_output_missing(tmp_path: Path) -> None:
    mock_ydl = MagicMock()
    mock_ydl.extract_info.return_value = {"title": "Missing"}
    mock_ydl.prepare_filename.return_value = str(tmp_path / "Missing.webm")
    mock_cm = MagicMock()
    mock_cm.__enter__.return_value = mock_ydl

    with (
        patch("video_audio_fetcher.extractor.is_ffmpeg_available", return_value=True),
        patch("video_audio_fetcher.extractor.yt_dlp.YoutubeDL", return_value=mock_cm),
    ):
        with pytest.raises(ExtractionError):
            fetch_audio("https://www.facebook.com/watch/?v=1", output_dir=tmp_path)
