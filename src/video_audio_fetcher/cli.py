"""Command-line interface for Video Audio Fetcher."""

from pathlib import Path
from typing import Optional

from rich.console import Console
from rich.markup import escape
from rich.panel import Panel
import typer
import uvicorn

from video_audio_fetcher.extractor import (
    AudioFetcherError,
    fetch_audio,
    inspect_video,
)
from video_audio_fetcher.models import AudioFormat, WhisperModelSize
from video_audio_fetcher.transcriber import fetch_and_transcribe

app = typer.Typer(
    name="vaf",
    help="Fetch audio from YouTube, Instagram, Facebook, and other video URLs.",
    no_args_is_help=True,
)
console = Console()


@app.command()
def fetch(
    url: str = typer.Argument(..., help="Video URL (YouTube, Instagram, Facebook, etc.)."),
    audio_format: AudioFormat = typer.Option(
        AudioFormat.MP3,
        "--format",
        "-f",
        case_sensitive=False,
        help="Output audio format.",
    ),
    quality: str = typer.Option(
        "192",
        "--quality",
        "-q",
        help="Audio bitrate in kbps (64, 96, 128, 192, 256, 320).",
    ),
    output: Path = typer.Option(
        Path("downloads"),
        "--output",
        "-o",
        help="Directory where extracted audio files are saved.",
    ),
    cookies_from_browser: Optional[str] = typer.Option(
        None,
        "--cookies-from-browser",
        "-c",
        help="Browser name to read cookies from (e.g. chrome, edge, firefox).",
    ),
) -> None:
    """Download a video and extract its audio."""
    with console.status("[bold cyan]Extracting audio...[/bold cyan]"):
        try:
            result = fetch_audio(
                url=url,
                output_dir=output,
                audio_format=audio_format,
                quality=quality,
                cookies_from_browser=cookies_from_browser,
            )
        except AudioFetcherError as exc:
            console.print(f"[bold red]Error:[/bold red] {escape(str(exc))}")
            raise typer.Exit(code=1) from exc

    size_mb = result.file_size_bytes / (1024 * 1024)
    console.print(
        Panel.fit(
            f"[bold green]Audio extracted successfully[/bold green]\n"
            f"Title:    {escape(result.title)}\n"
            f"Platform: {escape(result.platform.value)}\n"
            f"Format:   {escape(result.audio_format.value.upper())}\n"
            f"Size:     {size_mb:.2f} MB\n"
            f"Saved to: {escape(str(result.file_path))}",
            title="Video Audio Fetcher",
        )
    )


@app.command()
def info(
    url: str = typer.Argument(..., help="Video URL to inspect."),
    cookies_from_browser: Optional[str] = typer.Option(
        None,
        "--cookies-from-browser",
        "-c",
        help="Browser name to read cookies from.",
    ),
) -> None:
    """Inspect video metadata without downloading."""
    with console.status("[bold cyan]Fetching video metadata...[/bold cyan]"):
        try:
            meta = inspect_video(url=url, cookies_from_browser=cookies_from_browser)
        except AudioFetcherError as exc:
            console.print(f"[bold red]Error:[/bold red] {escape(str(exc))}")
            raise typer.Exit(code=1) from exc

    duration_str = f"{meta.duration:.0f}s" if meta.duration is not None else "Unknown"
    console.print(
        Panel.fit(
            f"Title:    {escape(meta.title)}\n"
            f"Platform: {escape(meta.platform.value)}\n"
            f"Uploader: {escape(meta.uploader or 'Unknown')}\n"
            f"Duration: {duration_str}",
            title="Video Info",
        )
    )


@app.command()
def transcribe(
    url: str = typer.Argument(..., help="Video URL to transcribe to text."),
    model_size: WhisperModelSize = typer.Option(
        WhisperModelSize.BASE,
        "--model",
        "-m",
        case_sensitive=False,
        help="Whisper model size (tiny, base, small, medium, large-v3).",
    ),
    language: Optional[str] = typer.Option(
        None,
        "--language",
        "-l",
        help="Optional ISO language code (e.g. en, hi, mr). Auto-detected if omitted.",
    ),
    output: Path = typer.Option(
        Path("downloads"),
        "--output",
        "-o",
        help="Directory where transcript .txt files are saved.",
    ),
    cookies_from_browser: Optional[str] = typer.Option(
        None,
        "--cookies-from-browser",
        "-c",
        help="Browser name to read cookies from (e.g. chrome, edge, firefox).",
    ),
) -> None:
    """Download video audio and transcribe it to text using Whisper."""
    with console.status("[bold cyan]Extracting audio & transcribing...[/bold cyan]"):
        try:
            result = fetch_and_transcribe(
                url=url,
                output_dir=output,
                model_size=model_size,
                language=language,
                cookies_from_browser=cookies_from_browser,
                save_txt=True,
            )
        except AudioFetcherError as exc:
            console.print(f"[bold red]Error:[/bold red] {escape(str(exc))}")
            raise typer.Exit(code=1) from exc

    console.print(
        Panel.fit(
            f"[bold green]Transcription completed[/bold green]\n"
            f"Title:    {escape(result.title)}\n"
            f"Platform: {escape(result.platform.value)}\n"
            f"Language: {escape(result.language)} ({result.language_probability:.0%})\n"
            f"Saved to: {escape(str(result.transcript_file_path))}\n\n"
            f"{escape(result.text or '(No speech detected)')}",
            title="Video Transcript",
        )
    )


@app.command()
def serve(
    host: str = typer.Option("127.0.0.1", "--host", help="Bind host."),
    port: int = typer.Option(8000, "--port", help="Bind port."),
    reload: bool = typer.Option(False, "--reload", help="Enable auto-reload."),
) -> None:
    """Start the FastAPI Web UI server."""
    uvicorn.run(
        "video_audio_fetcher.api:app",
        host=host,
        port=port,
        reload=reload,
    )


if __name__ == "__main__":
    app()
