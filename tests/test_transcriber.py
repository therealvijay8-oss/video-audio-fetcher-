"""Unit tests for speech-to-text transcription."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from video_audio_fetcher.extractor import InvalidURLError
from video_audio_fetcher.models import AudioFormat, FetchResult, Platform, WhisperModelSize
from video_audio_fetcher.transcriber import (
    TranscriptionError,
    fetch_and_transcribe,
    transcribe_audio_file,
)


def test_transcribe_audio_file_success(tmp_path: Path) -> None:
    audio = tmp_path / "sample.mp3"
    audio.write_bytes(b"fake-audio")

    mock_segments = [
        SimpleNamespace(start=0.0, end=2.5, text=" Hello world "),
        SimpleNamespace(start=2.5, end=5.0, text=" This is a test. "),
    ]
    mock_info = SimpleNamespace(language="en", language_probability=0.98)
    mock_model = MagicMock()
    mock_model.transcribe.return_value = (iter(mock_segments), mock_info)

    with (
        patch("video_audio_fetcher.transcriber._decode_audio_to_float32", return_value=[0.0]),
        patch("video_audio_fetcher.transcriber._load_whisper_model", return_value=mock_model),
    ):
        text, segments, lang, prob = transcribe_audio_file(audio, WhisperModelSize.BASE)

    assert text == "Hello world This is a test."
    assert len(segments) == 2
    assert lang == "en"
    assert prob == 0.98


def test_transcribe_audio_file_missing_raises(tmp_path: Path) -> None:
    with pytest.raises(TranscriptionError):
        transcribe_audio_file(tmp_path / "nonexistent.mp3")


def test_transcribe_rejects_invalid_language(tmp_path: Path) -> None:
    audio = tmp_path / "sample.mp3"
    audio.write_bytes(b"fake")
    with pytest.raises(InvalidURLError):
        transcribe_audio_file(audio, language="invalid_lang_12345")


def test_fetch_and_transcribe_saves_txt(tmp_path: Path) -> None:
    out_dir = tmp_path / "out"
    fake_audio = tmp_path / "reel_123.mp3"
    fake_audio.write_bytes(b"fake-mp3")

    mock_fetch = FetchResult(
        title="Instagram Reel",
        platform=Platform.INSTAGRAM,
        audio_format=AudioFormat.MP3,
        file_path=fake_audio,
        filename="reel_123.mp3",
        file_size_bytes=8,
        duration=15.0,
        uploader="creator",
    )

    with (
        patch("video_audio_fetcher.transcriber.fetch_audio", return_value=mock_fetch),
        patch(
            "video_audio_fetcher.transcriber.transcribe_audio_file",
            return_value=("Namaskar mitrano", [], "mr", 0.95),
        ),
    ):
        res = fetch_and_transcribe(
            url="https://www.instagram.com/reel/123/",
            output_dir=out_dir,
            save_txt=True,
        )

    assert res.text == "Namaskar mitrano"
    assert res.language == "mr"
    assert res.transcript_filename == "reel_123.txt"
    assert (out_dir / "reel_123.txt").read_text(encoding="utf-8") == "Namaskar mitrano"


def test_transcribe_retries_with_devanagari_prompt_on_arabic_script(tmp_path: Path) -> None:
    audio = tmp_path / "hi.mp3"
    audio.write_bytes(b"fake")

    urdu_segs = [SimpleNamespace(start=0.0, end=2.0, text="آپ کیسے ہیں")]
    devanagari_segs = [SimpleNamespace(start=0.0, end=2.0, text="आप कैसे हैं")]
    info = SimpleNamespace(language="hi", language_probability=0.96)

    mock_model = MagicMock()
    mock_model.transcribe.side_effect = [
        (iter(urdu_segs), info),
        (iter(devanagari_segs), info),
    ]

    with (
        patch("video_audio_fetcher.transcriber._decode_audio_to_float32", return_value=[0.0]),
        patch("video_audio_fetcher.transcriber._load_whisper_model", return_value=mock_model),
    ):
        text, _, lang, _ = transcribe_audio_file(audio, WhisperModelSize.BASE)

    assert lang == "hi"
    assert text == "आप कैसे हैं"
    assert mock_model.transcribe.call_count == 2
