import re
import tempfile
from dataclasses import dataclass
from pathlib import Path

from autocut.engine import (
    FFmpegExecutionError,
    VerticalStyle,
    concatenate_segments,
    cut_segment,
)
from autocut.parser import CutMode, CutPlan, CutSegment
from autocut.video_info import VideoMetadata


class ExportError(Exception):
    """Error lanzado durante la planificación o exportación de cortes."""


@dataclass(slots=True)
class ExportResult:
    """Resultado consolidado de una operación de exportación."""

    mode: CutMode
    output_files: list[Path]
    kept_segments: list[CutSegment]
    fast_mode: bool
    vertical: bool = True
    vertical_style: VerticalStyle = "blur_pad"


def _sanitize_label(label: str) -> str:
    """Normaliza una etiqueta de segmento para usarla en nombres de archivo."""
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", label.strip())
    return cleaned.strip("_")


def compute_kept_segments(
    cuts_to_remove: list[CutSegment],
    total_duration: float,
    min_gap: float = 0.05,
) -> list[CutSegment]:
    """Calcula los intervalos complementarios que se conservarán en modo remove."""
    kept: list[CutSegment] = []
    cursor = 0.0

    for seg in cuts_to_remove:
        if seg.start - cursor >= min_gap:
            kept.append(CutSegment(start=round(cursor, 6), end=round(seg.start, 6)))
        cursor = max(cursor, seg.end)

    if total_duration - cursor >= min_gap:
        kept.append(CutSegment(start=round(cursor, 6), end=round(total_duration, 6)))

    return kept


def export_cuts(
    metadata: VideoMetadata,
    plan: CutPlan,
    output_dir: Path = Path("data/output"),
    fast: bool = False,
    vertical: bool = True,
    vertical_style: VerticalStyle = "blur_pad",
) -> ExportResult:
    """Ejecuta el plan de corte y genera los archivos finales en formato vertical."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = metadata.path.stem
    ext = ".mp4"

    try:
        if plan.mode == "extract":
            created_files: list[Path] = []
            for idx, seg in enumerate(plan.cuts, start=1):
                safe_label = _sanitize_label(seg.label) if seg.label else ""
                suffix = f"_{safe_label}" if safe_label else ""
                clip_path = out_dir / f"{stem}_{idx:02d}{suffix}{ext}"
                cut_segment(
                    input_path=metadata.path,
                    output_path=clip_path,
                    start=seg.start,
                    end=seg.end,
                    has_audio=metadata.has_audio,
                    fast=fast,
                    vertical=vertical,
                    vertical_style=vertical_style,
                )
                created_files.append(clip_path)

            return ExportResult(
                mode="extract",
                output_files=created_files,
                kept_segments=list(plan.cuts),
                fast_mode=fast,
                vertical=vertical,
                vertical_style=vertical_style,
            )

        kept_segments = compute_kept_segments(plan.cuts, metadata.duration)
        if not kept_segments:
            raise ExportError(
                "No quedan segmentos válidos para conservar tras aplicar los cortes."
            )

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
                    vertical=vertical,
                    vertical_style=vertical_style,
                )
                part_paths.append(part_path)

            final_output = out_dir / f"{stem}_edited{ext}"
            concatenate_segments(part_paths, final_output)

        return ExportResult(
            mode="remove",
            output_files=[final_output],
            kept_segments=kept_segments,
            fast_mode=fast,
            vertical=vertical,
            vertical_style=vertical_style,
        )
    except FFmpegExecutionError as exc:
        raise ExportError(str(exc)) from exc
