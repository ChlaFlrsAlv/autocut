import subprocess
import tempfile
from pathlib import Path
from typing import Literal

VERTICAL_WIDTH = 1080
VERTICAL_HEIGHT = 1920

VerticalStyle = Literal["blur_pad", "crop"]

VERTICAL_CROP_FILTER = (
    f"scale={VERTICAL_WIDTH}:{VERTICAL_HEIGHT}:force_original_aspect_ratio=increase,"
    f"crop={VERTICAL_WIDTH}:{VERTICAL_HEIGHT},setsar=1"
)

VERTICAL_BLUR_PAD_FILTER = (
    "split=2[bg][fg];"
    f"[bg]scale={VERTICAL_WIDTH}:{VERTICAL_HEIGHT}:force_original_aspect_ratio=increase,"
    f"crop={VERTICAL_WIDTH}:{VERTICAL_HEIGHT},gblur=sigma=28,eq=brightness=-0.06[bg_blur];"
    f"[fg]scale={VERTICAL_WIDTH}:{VERTICAL_HEIGHT}:force_original_aspect_ratio=decrease[fg_scaled];"
    "[bg_blur][fg_scaled]overlay=(W-w)/2:(H-h)/2,setsar=1"
)


class FFmpegExecutionError(Exception):
    """Error lanzado cuando FFmpeg falla durante el corte o concatenación."""


def _resolve_vertical_filter(style: VerticalStyle) -> str:
    """Devuelve el filtro FFmpeg correspondiente al estilo vertical elegido."""
    if style == "crop":
        return VERTICAL_CROP_FILTER
    return VERTICAL_BLUR_PAD_FILTER


def cut_segment(
    input_path: Path,
    output_path: Path,
    start: float,
    end: float,
    has_audio: bool,
    fast: bool = False,
    vertical: bool = True,
    vertical_style: VerticalStyle = "blur_pad",
) -> Path:
    """Extrae un segmento de video y lo reencuadra en vertical 9:16 por defecto."""
    duration = round(end - start, 6)
    if duration <= 0:
        raise FFmpegExecutionError(
            f"Duración inválida ({duration}s) para el segmento {start}-{end}."
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)

    cmd: list[str] = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
    ]

    if fast and not vertical:
        cmd.extend(
            [
                "-ss",
                f"{start:.6f}",
                "-i",
                str(input_path),
                "-t",
                f"{duration:.6f}",
                "-c",
                "copy",
                "-avoid_negative_ts",
                "make_zero",
            ]
        )
    else:
        preset = "ultrafast" if fast else "medium"
        cmd.extend(
            [
                "-ss",
                f"{start:.6f}",
                "-i",
                str(input_path),
                "-t",
                f"{duration:.6f}",
            ]
        )
        if vertical:
            cmd.extend(["-vf", _resolve_vertical_filter(vertical_style)])

        cmd.extend(
            [
                "-c:v",
                "libx264",
                "-preset",
                preset,
                "-crf",
                "23",
                "-pix_fmt",
                "yuv420p",
            ]
        )
        if has_audio:
            cmd.extend(["-c:a", "aac", "-b:a", "128k"])
        else:
            cmd.append("-an")

    cmd.append(str(output_path))

    try:
        subprocess.run(cmd, capture_output=True, text=True, check=True)
    except subprocess.CalledProcessError as exc:
        stderr = exc.stderr.strip() if exc.stderr else "Error desconocido de FFmpeg"
        raise FFmpegExecutionError(f"Fallo al recortar el segmento: {stderr}") from exc

    return output_path


def concatenate_segments(segment_paths: list[Path], output_path: Path) -> Path:
    """Une múltiples segmentos con códecs homogéneos mediante el demuxer concat."""
    if not segment_paths:
        raise FFmpegExecutionError("No se proporcionaron segmentos para concatenar.")

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".txt", delete=False, encoding="utf-8"
    ) as list_file:
        list_path = Path(list_file.name)
        for seg_path in segment_paths:
            escaped = str(seg_path.resolve()).replace("'", "'\\''")
            list_file.write(f"file '{escaped}'\n")

    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "concat",
        "-safe",
        "0",
        "-i",
        str(list_path),
        "-c",
        "copy",
        str(output_path),
    ]

    try:
        subprocess.run(cmd, capture_output=True, text=True, check=True)
    except subprocess.CalledProcessError as exc:
        stderr = exc.stderr.strip() if exc.stderr else "Error desconocido de FFmpeg"
        raise FFmpegExecutionError(
            f"Fallo al concatenar los segmentos: {stderr}"
        ) from exc
    finally:
        list_path.unlink(missing_ok=True)

    return output_path
