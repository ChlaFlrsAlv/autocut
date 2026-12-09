import re
from collections.abc import Callable
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import yt_dlp

YOUTUBE_HOSTS = {
    "youtube.com",
    "www.youtube.com",
    "m.youtube.com",
    "youtu.be",
    "www.youtu.be",
}
VIDEO_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{11}$")


class DownloadError(Exception):
    """Error lanzado cuando falla la validación o descarga desde YouTube."""


def extract_youtube_video_id(url: str) -> str:
    """Extrae y valida el identificador de 11 caracteres de una URL de YouTube."""
    cleaned = url.strip()
    if not cleaned:
        raise DownloadError("Ingresa una URL de YouTube válida.")

    parsed = urlparse(cleaned)
    host = parsed.netloc.lower()
    if host not in YOUTUBE_HOSTS:
        raise DownloadError(
            "La URL no pertenece a YouTube (usa youtube.com o youtu.be)."
        )

    video_id: str | None = None
    if host.endswith("youtu.be"):
        parts = [p for p in parsed.path.split("/") if p]
        video_id = parts[0] if parts else None
    elif parsed.path == "/watch":
        video_id = parse_qs(parsed.query).get("v", [None])[0]
    elif parsed.path.startswith(("/shorts/", "/embed/", "/live/")):
        parts = [p for p in parsed.path.split("/") if p]
        video_id = parts[1] if len(parts) >= 2 else None

    if not video_id or not VIDEO_ID_PATTERN.match(video_id):
        raise DownloadError(
            "No se pudo identificar un ID de video válido en la URL proporcionada."
        )

    return video_id


def find_cached_video(video_id: str, output_dir: Path) -> Path | None:
    """Busca si el video ya fue descargado previamente en data/input/."""
    if not output_dir.exists():
        return None
    matches = sorted(output_dir.glob(f"yt_{video_id}_*.mp4"))
    for candidate in matches:
        if candidate.is_file() and candidate.stat().st_size > 0:
            return candidate
    return None


def download_youtube_video(
    url: str,
    output_dir: Path = Path("data/input"),
    force_download: bool = False,
    ydl_factory: Callable[[dict[str, Any]], Any] | None = None,
) -> tuple[Path, str]:
    """Descarga un video de YouTube en formato MP4 compatible con navegador."""
    video_id = extract_youtube_video_id(url)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not force_download:
        cached = find_cached_video(video_id, output_dir)
        if cached is not None:
            readable_title = cached.stem.removeprefix(f"yt_{video_id}_").replace("_", " ")
            return cached, readable_title or video_id

    ydl_opts: dict[str, Any] = {
        "format": (
            "bestvideo[ext=mp4][vcodec^=avc1]+bestaudio[ext=m4a]/"
            "best[ext=mp4]/best"
        ),
        "merge_output_format": "mp4",
        "outtmpl": str(output_dir / f"yt_{video_id}_%(title).70s.%(ext)s"),
        "restrictfilenames": True,
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
    }

    factory = ydl_factory or yt_dlp.YoutubeDL
    try:
        with factory(ydl_opts) as ydl:
            info = ydl.extract_info(url.strip(), download=True)
            if not isinstance(info, dict):
                raise DownloadError("YouTube no devolvió metadatos válidos del video.")
            raw_filepath = Path(ydl.prepare_filename(info))
            final_path = raw_filepath.with_suffix(".mp4")
            if not final_path.exists():
                cached_after = find_cached_video(video_id, output_dir)
                if cached_after is not None:
                    final_path = cached_after
            title = str(info.get("title") or video_id).strip()
    except DownloadError:
        raise
    except Exception as exc:
        raise DownloadError(
            f"No se pudo descargar el video de YouTube: {exc}"
        ) from exc

    if not final_path.is_file() or final_path.stat().st_size == 0:
        raise DownloadError(
            "La descarga finalizó sin generar un archivo MP4 válido."
        )

    return final_path, title
