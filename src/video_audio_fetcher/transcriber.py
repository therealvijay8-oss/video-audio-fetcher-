"""Speech-to-text transcription powered by faster-whisper."""

from functools import lru_cache
from pathlib import Path
import re
import subprocess
import tempfile
from typing import Optional

from faster_whisper import WhisperModel
import numpy as np

from video_audio_fetcher.extractor import (
    AudioFetcherError,
    InvalidURLError,
    fetch_audio,
)
from video_audio_fetcher.models import (
    AudioFormat,
    TranscriptResult,
    TranscriptSegment,
    WhisperModelSize,
)

_LANGUAGE_CODE_RE = re.compile(r"^[a-zA-Z]{2,3}(-[a-zA-Z0-9]{2,4})?$")
_SAMPLE_RATE = 16000
_ARABIC_SCRIPT_RE = re.compile(r"[\u0600-\u06FF]")
_DEVANAGARI_PROMPTS: dict[str, str] = {
    "hi": "यह हिंदी भाषा में देवनागरी लिपि में लिखा गया पाठ है।",
    "mr": "हे मराठी भाषेत देवनागरी लिपीत लिहिलेले आहे.",
}


class TranscriptionError(AudioFetcherError):
    """Raised when audio transcription fails."""


@lru_cache(maxsize=2)
def _load_whisper_model(
    model_size: str,
    device: str = "cpu",
    compute_type: str = "int8",
) -> WhisperModel:
    """Load and cache a faster-whisper model instance."""
    return WhisperModel(model_size, device=device, compute_type=compute_type)


def _decode_audio_to_float32(audio_path: Path) -> np.ndarray:
    """Decode an audio file to 16kHz mono float32 PCM using ffmpeg."""
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-threads",
        "0",
        "-i",
        str(audio_path),
        "-f",
        "s16le",
        "-ac",
        "1",
        "-acodec",
        "pcm_s16le",
        "-ar",
        str(_SAMPLE_RATE),
        "-",
    ]
    proc = subprocess.run(cmd, capture_output=True, check=False)
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace").strip()
        raise TranscriptionError(f"ffmpeg failed to decode audio: {err}")
    return np.frombuffer(proc.stdout, np.int16).astype(np.float32) / 32768.0


def _validate_language(language: Optional[str]) -> Optional[str]:
    """Validate an optional ISO language code."""
    if language is None:
        return None
    cleaned = language.strip().lower()
    if not cleaned:
        return None
    if not _LANGUAGE_CODE_RE.match(cleaned):
        raise InvalidURLError(
            f"Invalid language code '{language}'. Use ISO codes like 'en', 'hi', or 'mr'."
        )
    return cleaned


def transcribe_audio_file(
    audio_path: Path | str,
    model_size: WhisperModelSize = WhisperModelSize.BASE,
    language: Optional[str] = None,
) -> tuple[str, list[TranscriptSegment], str, float]:
    """Transcribe a local audio file and return text, segments, language, and probability."""
    path = Path(audio_path)
    if not path.is_file():
        raise TranscriptionError(f"Audio file not found: {path}")

    lang_code = _validate_language(language)
    try:
        audio_data = _decode_audio_to_float32(path)
        model = _load_whisper_model(model_size.value)
        prompt = _DEVANAGARI_PROMPTS.get(lang_code or "")
        raw_segments, info = model.transcribe(
            audio_data,
            language=lang_code,
            initial_prompt=prompt,
            vad_filter=True,
        )
        segments = [
            TranscriptSegment(
                start=round(float(seg.start), 2),
                end=round(float(seg.end), 2),
                text=seg.text.strip(),
            )
            for seg in raw_segments
            if seg.text.strip()
        ]
        detected_lang = getattr(info, "language", lang_code or "unknown")
        full_text = " ".join(seg.text for seg in segments).strip()

        # If auto-detected Hindi/Marathi came out in Perso-Arabic/Urdu script, re-decode with Devanagari prompt.
        if (
            lang_code is None
            and detected_lang in _DEVANAGARI_PROMPTS
            and _ARABIC_SCRIPT_RE.search(full_text)
        ):
            raw_segments, info = model.transcribe(
                audio_data,
                language=detected_lang,
                initial_prompt=_DEVANAGARI_PROMPTS[detected_lang],
                vad_filter=True,
            )
            segments = [
                TranscriptSegment(
                    start=round(float(seg.start), 2),
                    end=round(float(seg.end), 2),
                    text=seg.text.strip(),
                )
                for seg in raw_segments
                if seg.text.strip()
            ]
            full_text = " ".join(seg.text for seg in segments).strip()
    except TranscriptionError:
        raise
    except Exception as exc:
        raise TranscriptionError(f"Failed to transcribe audio: {exc}") from exc

    prob = round(float(getattr(info, "language_probability", 0.0)), 4)
    return full_text, segments, detected_lang, prob


def fetch_and_transcribe(
    url: str,
    output_dir: Optional[Path | str] = None,
    model_size: WhisperModelSize = WhisperModelSize.BASE,
    language: Optional[str] = None,
    cookies_from_browser: Optional[str] = None,
    save_txt: bool = True,
) -> TranscriptResult:
    """Download video audio, transcribe it to text, and optionally save a .txt file."""
    lang_code = _validate_language(language)
    with tempfile.TemporaryDirectory(prefix="vaf_transcribe_") as tmp_dir:
        fetch_res = fetch_audio(
            url=url,
            output_dir=Path(tmp_dir),
            audio_format=AudioFormat.MP3,
            quality="128",
            cookies_from_browser=cookies_from_browser,
        )
        full_text, segments, detected_lang, prob = transcribe_audio_file(
            audio_path=fetch_res.file_path,
            model_size=model_size,
            language=lang_code,
        )

    transcript_path: Optional[Path] = None
    transcript_filename: Optional[str] = None
    if save_txt and output_dir is not None:
        target_dir = Path(output_dir).resolve()
        target_dir.mkdir(parents=True, exist_ok=True)
        txt_name = f"{fetch_res.file_path.stem}.txt"
        transcript_path = (target_dir / txt_name).resolve()
        transcript_path.write_text(full_text, encoding="utf-8")
        transcript_filename = transcript_path.name

    return TranscriptResult(
        title=fetch_res.title,
        platform=fetch_res.platform,
        language=detected_lang,
        language_probability=prob,
        text=full_text,
        segments=segments,
        duration=fetch_res.duration,
        uploader=fetch_res.uploader,
        transcript_file_path=transcript_path,
        transcript_filename=transcript_filename,
    )
