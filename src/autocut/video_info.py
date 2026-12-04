import json
import subprocess
from pathlib import Path

from pydantic import BaseModel, Field


class VideoInspectionError(Exception):
    """Error lanzado cuando un archivo multimedia no puede inspeccionarse."""


class VideoMetadata(BaseModel):
    """Metadatos técnicos esenciales extraídos mediante ffprobe."""

    path: Path
    duration: float = Field(gt=0, description="Duración total en segundos")
    fps: float = Field(gt=0, description="Fotogramas por segundo")
    width: int = Field(gt=0, description="Ancho en píxeles")
    height: int = Field(gt=0, description="Alto en píxeles")
    video_codec: str
    has_audio: bool
    audio_codec: str | None = None


def _parse_fps(rate_str: str | None) -> float:
    """Convierte una tasa racional de ffprobe (ej. '30000/1001') a flotante."""
    if not rate_str or rate_str == "0/0":
        raise VideoInspectionError("No se pudo determinar el FPS del video.")

    if "/" in rate_str:
        num_str, den_str = rate_str.split("/", maxsplit=1)
        numerator = float(num_str)
        denominator = float(den_str)
        if denominator == 0:
            raise VideoInspectionError(f"Tasa de fotogramas inválida: {rate_str}")
        return round(numerator / denominator, 3)

    return round(float(rate_str), 3)


def inspect_video(video_path: str | Path) -> VideoMetadata:
    """Inspecciona un archivo de video con ffprobe y devuelve sus metadatos."""
    path = Path(video_path)
    if not path.exists() or not path.is_file():
        raise VideoInspectionError(f"El archivo no existe: {path}")

    cmd = [
        "ffprobe",
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(path),
    ]

    try:
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        payload = json.loads(result.stdout)
    except FileNotFoundError as exc:
        raise VideoInspectionError(
            "ffprobe no está disponible en el sistema."
        ) from exc
    except (subprocess.CalledProcessError, json.JSONDecodeError) as exc:
        raise VideoInspectionError(
            f"El archivo está dañado o no es un video válido: {path}"
        ) from exc

    streams = payload.get("streams", [])
    video_stream = next(
        (s for s in streams if s.get("codec_type") == "video"), None
    )
    if video_stream is None:
        raise VideoInspectionError(f"No se encontró pista de video en: {path}")

    audio_stream = next(
        (s for s in streams if s.get("codec_type") == "audio"), None
    )

    raw_duration = payload.get("format", {}).get("duration") or video_stream.get(
        "duration"
    )
    if raw_duration is None:
        raise VideoInspectionError(f"No se pudo obtener la duración de: {path}")

    duration = float(raw_duration)
    if duration <= 0:
        raise VideoInspectionError(f"Duración inválida ({duration}s) en: {path}")

    fps = _parse_fps(
        video_stream.get("avg_frame_rate") or video_stream.get("r_frame_rate")
    )

    return VideoMetadata(
        path=path,
        duration=duration,
        fps=fps,
        width=int(video_stream["width"]),
        height=int(video_stream["height"]),
        video_codec=str(video_stream["codec_name"]),
        has_audio=audio_stream is not None,
        audio_codec=str(audio_stream["codec_name"]) if audio_stream else None,
    )
