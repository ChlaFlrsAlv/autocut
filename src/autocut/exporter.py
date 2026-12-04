import re
import subprocess
import tempfile
from pathlib import Path

from pydantic import BaseModel

from autocut.engine import FFmpegExecutionError, cut_segment
from autocut.parser import (
    CutMode,
    CutPlan,
    CutSegment,
    TimestampParseError,
    validate_cut_plan,
)
from autocut.video_info import VideoMetadata


class ExportError(Exception):
    """Error lanzado durante la exportación de clips o ensamblaje final."""


class ExportResult(BaseModel):
    """Resultado estructurado de una operación de exportación."""

    mode: CutMode
    output_files: list[Path]
    kept_segments: list[CutSegment]
    fast_mode: bool


def _sanitize_label(label: str | None, fallback: str) -> str:
    """Limpia etiquetas de usuario para generar nombres de archivo seguros."""
    if not label:
        return fallback
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", label.strip()).strip("_")
    return cleaned if cleaned else fallback


def compute_kept_segments(
    cuts: list[CutSegment],
    total_duration: float,
    min_segment_duration: float = 0.05,
) -> list[CutSegment]:
    """Calcula los intervalos complementarios que sobreviven en modo 'remove'."""
    kept: list[CutSegment] = []
    cursor = 0.0

    for cut in cuts:
        if cut.start - cursor >= min_segment_duration:
            kept.append(CutSegment(start=round(cursor, 6), end=round(cut.start, 6)))
        cursor = max(cursor, cut.end)

    if total_duration - cursor >= min_segment_duration:
        kept.append(CutSegment(start=round(cursor, 6), end=round(total_duration, 6)))

    if not kept:
        raise ExportError(
            "No quedan segmentos de video válidos tras eliminar los cortes indicados."
        )

    return kept


def concatenate_segments(segment_paths: list[Path], output_path: Path) -> Path:
    """Une múltiples segmentos en un video continuo usando el demuxer concat."""
    if not segment_paths:
        raise ExportError("No hay segmentos para concatenar.")

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="autocut_concat_") as tmp_dir:
        list_file = Path(tmp_dir) / "concat_list.txt"
        lines: list[str] = []
        for seg_path in segment_paths:
            escaped = seg_path.resolve().as_posix().replace("'", "'\\''")
            lines.append(f"file '{escaped}'")
        list_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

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
            str(list_file),
            "-c",
            "copy",
            str(output_path),
        ]

        try:
            subprocess.run(cmd, capture_output=True, text=True, check=True)
        except subprocess.CalledProcessError as exc:
            stderr = exc.stderr.strip() if exc.stderr else "Error en concatenación"
            raise ExportError(f"Fallo al ensamblar el video final: {stderr}") from exc

    return output_path


def export_cuts(
    metadata: VideoMetadata,
    plan: CutPlan,
    output_dir: str | Path,
    fast: bool = False,
) -> ExportResult:
    """Ejecuta un CutPlan en modo 'extract' (clips) o 'remove' (ensamblaje)."""
    try:
        validate_cut_plan(plan, max_duration=metadata.duration)
    except TimestampParseError as exc:
        raise ExportError(str(exc)) from exc

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = metadata.path.stem
    ext = metadata.path.suffix or ".mp4"

    try:
        if plan.mode == "extract":
            created_files: list[Path] = []
            for idx, seg in enumerate(plan.cuts, start=1):
                tag = _sanitize_label(seg.label, f"clip_{idx:02d}")
                clip_path = out_dir / f"{stem}_{idx:02d}_{tag}{ext}"
                cut_segment(
                    input_path=metadata.path,
                    output_path=clip_path,
                    start=seg.start,
                    end=seg.end,
                    has_audio=metadata.has_audio,
                    fast=fast,
                )
                created_files.append(clip_path)

            return ExportResult(
                mode="extract",
                output_files=created_files,
                kept_segments=list(plan.cuts),
                fast_mode=fast,
            )

        kept_segments = compute_kept_segments(plan.cuts, metadata.duration)
        with tempfile.TemporaryDirectory(prefix="autocut_parts_") as tmp_parts_dir:
            part_paths: list[Path] = []
            for idx, seg in enumerate(kept_segments, start=1):
                part_path = Path(tmp_parts_dir) / f"part_{idx:03d}{ext}"
                cut_segment(
                    input_path=metadata.path,
                    output_path=part_path,
                    start=seg.start,
                    end=seg.end,
                    has_audio=metadata.has_audio,
                    fast=fast,
                )
                part_paths.append(part_path)

            final_output = out_dir / f"{stem}_edited{ext}"
            concatenate_segments(part_paths, final_output)

        return ExportResult(
            mode="remove",
            output_files=[final_output],
            kept_segments=kept_segments,
            fast_mode=fast,
        )
    except FFmpegExecutionError as exc:
        raise ExportError(str(exc)) from exc
