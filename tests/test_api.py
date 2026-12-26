"""API tests for FastAPI backend."""

from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from video_audio_fetcher.api import app
from video_audio_fetcher.models import (
    AudioFormat,
    FetchResult,
    Platform,
    TranscriptResult,
    TranscriptSegment,
    VideoMetadata,
)

client = TestClient(app)


def test_index_serves_html() -> None:
    res = client.get("/")
    assert res.status_code == 200
    assert "Video Audio Fetcher" in res.text


def test_health_endpoint() -> None:
    with patch("video_audio_fetcher.api.is_ffmpeg_available", return_value=True):
        res = client.get("/health")
    assert res.status_code == 200
    assert res.json() == {"status": "ok", "ffmpeg_available": True}


def test_api_info_success() -> None:
    meta = VideoMetadata(
        title="Reel Title",
        url="https://www.instagram.com/reel/123/",
        platform=Platform.INSTAGRAM,
        duration=15.0,
        uploader="user",
    )
    with patch("video_audio_fetcher.api.inspect_video", return_value=meta):
        res = client.post("/api/info", json={"url": "https://www.instagram.com/reel/123/"})

    assert res.status_code == 200
    assert res.json()["platform"] == "instagram"
    assert res.json()["title"] == "Reel Title"


def test_api_fetch_and_download(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("VAF_DOWNLOADS_DIR", str(tmp_path))
    audio_file = tmp_path / "song.mp3"
    audio_file.write_bytes(b"audio-bytes")

    mock_result = FetchResult(
        title="Song",
        platform=Platform.YOUTUBE,
        audio_format=AudioFormat.MP3,
        file_path=audio_file,
        filename="song.mp3",
        file_size_bytes=len(b"audio-bytes"),
    )
    with patch("video_audio_fetcher.api.fetch_audio", return_value=mock_result):
        res = client.post(
            "/api/fetch",
            json={"url": "https://youtu.be/abc", "audio_format": "mp3", "quality": "192"},
        )

    assert res.status_code == 200
    body = res.json()
    assert body["download_url"] == "/api/download/song.mp3"

    dl = client.get(body["download_url"])
    assert dl.status_code == 200
    assert dl.content == b"audio-bytes"


def test_api_download_rejects_traversal(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("VAF_DOWNLOADS_DIR", str(tmp_path))
    res = client.get("/api/download/..%5Csecret.txt")
    assert res.status_code == 400


def test_api_download_rejects_null_byte(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("VAF_DOWNLOADS_DIR", str(tmp_path))
    res = client.get("/api/download/a%00b.mp3")
    assert res.status_code == 400


def test_api_download_allows_double_dot_in_title(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("VAF_DOWNLOADS_DIR", str(tmp_path))
    audio_file = tmp_path / "Wait..What_abc_.mp3"
    audio_file.write_bytes(b"ok")
    res = client.get("/api/download/Wait..What_abc_.mp3")
    assert res.status_code == 200
    assert res.content == b"ok"


def test_api_transcribe_success(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("VAF_DOWNLOADS_DIR", str(tmp_path))
    txt_file = tmp_path / "video.txt"
    txt_file.write_text("Hello from video", encoding="utf-8")

    mock_res = TranscriptResult(
        title="Test Video",
        platform=Platform.YOUTUBE,
        language="en",
        language_probability=0.99,
        text="Hello from video",
        segments=[TranscriptSegment(start=0.0, end=2.0, text="Hello from video")],
        duration=2.0,
        uploader="Tester",
        transcript_file_path=txt_file,
        transcript_filename="video.txt",
    )
    with patch("video_audio_fetcher.api.fetch_and_transcribe", return_value=mock_res):
        res = client.post(
            "/api/transcribe",
            json={"url": "https://youtu.be/abc", "model_size": "base"},
        )

    assert res.status_code == 200
    body = res.json()
    assert body["text"] == "Hello from video"
    assert body["language"] == "en"
    assert body["download_url"] == "/api/download/video.txt"
