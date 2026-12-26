"""CLI tests for Video Audio Fetcher."""

from pathlib import Path
from unittest.mock import patch

from typer.testing import CliRunner

from video_audio_fetcher.cli import app
from video_audio_fetcher.models import (
    AudioFormat,
    FetchResult,
    Platform,
    TranscriptResult,
    VideoMetadata,
)

runner = CliRunner()


def test_cli_info_command() -> None:
    meta = VideoMetadata(
        title="FB Video",
        url="https://www.facebook.com/watch/?v=1",
        platform=Platform.FACEBOOK,
        duration=30.0,
        uploader="Page",
    )
    with patch("video_audio_fetcher.cli.inspect_video", return_value=meta):
        result = runner.invoke(app, ["info", "https://www.facebook.com/watch/?v=1"])

    assert result.exit_code == 0
    assert "FB Video" in result.stdout
    assert "facebook" in result.stdout


def test_cli_fetch_command(tmp_path: Path) -> None:
    audio_file = tmp_path / "track.wav"
    audio_file.write_bytes(b"wav-bytes")
    fetch_res = FetchResult(
        title="Track",
        platform=Platform.YOUTUBE,
        audio_format=AudioFormat.WAV,
        file_path=audio_file,
        filename="track.wav",
        file_size_bytes=9,
    )
    with patch("video_audio_fetcher.cli.fetch_audio", return_value=fetch_res):
        result = runner.invoke(
            app,
            ["fetch", "https://youtu.be/abc", "--format", "wav", "--output", str(tmp_path)],
        )

    assert result.exit_code == 0
    assert "Audio extracted successfully" in result.stdout
    assert "WAV" in result.stdout


def test_cli_escapes_rich_markup_in_title() -> None:
    meta = VideoMetadata(
        title="Track [/red] [bold]Test",
        url="https://youtu.be/abc",
        platform=Platform.YOUTUBE,
        duration=12.0,
        uploader="User[/cyan]",
    )
    with patch("video_audio_fetcher.cli.inspect_video", return_value=meta):
        result = runner.invoke(app, ["info", "https://youtu.be/abc"])

    assert result.exit_code == 0
    assert "Track [/red] [bold]Test" in result.stdout


def test_cli_transcribe_command(tmp_path: Path) -> None:
    txt_file = tmp_path / "reel.txt"
    txt_file.write_text("Hello world", encoding="utf-8")
    mock_res = TranscriptResult(
        title="Reel [Test]",
        platform=Platform.INSTAGRAM,
        language="en",
        language_probability=0.97,
        text="Hello world",
        segments=[],
        transcript_file_path=txt_file,
        transcript_filename="reel.txt",
    )
    with patch("video_audio_fetcher.cli.fetch_and_transcribe", return_value=mock_res):
        result = runner.invoke(
            app,
            ["transcribe", "https://www.instagram.com/reel/123/", "--output", str(tmp_path)],
        )

    assert result.exit_code == 0
    assert "Transcription completed" in result.stdout
    assert "Hello world" in result.stdout
