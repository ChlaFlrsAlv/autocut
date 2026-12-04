import subprocess
from pathlib import Path


class FFmpegExecutionError(Exception):
    """Error lanzado cuando FFmpeg falla al procesar un segmento de video."""


def cut_segment(
    input_path: Path,
    output_path: Path,
    start: float,
    end: float,
    has_audio: bool,
    fast: bool = False,
) -> Path:
    """Recorta un intervalo [start, end] de un video usando modo preciso o rápido."""
    if end <= start:
        raise FFmpegExecutionError(
            f"Intervalo inválido para corte: inicio={start}s, fin={end}s."
        )

    duration = round(end - start, 6)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    cmd: list[str] = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-ss",
        f"{start:.6f}",
        "-i",
        str(input_path),
        "-t",
        f"{duration:.6f}",
    ]

    if fast:
        cmd.extend(["-c", "copy"])
    else:
        cmd.extend(
            [
                "-c:v",
                "libx264",
                "-crf",
                "18",
                "-preset",
                "fast",
                "-pix_fmt",
                "yuv420p",
            ]
        )
        if has_audio:
            cmd.extend(["-c:a", "aac", "-b:a", "192k"])
        else:
            cmd.extend(["-an"])

    cmd.append(str(output_path))

    try:
        subprocess.run(cmd, capture_output=True, text=True, check=True)
    except FileNotFoundError as exc:
        raise FFmpegExecutionError("ffmpeg no está disponible en el sistema.") from exc
    except subprocess.CalledProcessError as exc:
        stderr = exc.stderr.strip() if exc.stderr else "Error desconocido en FFmpeg"
        raise FFmpegExecutionError(f"Fallo al recortar segmento: {stderr}") from exc

    return output_path
