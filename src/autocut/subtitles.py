import re
from pathlib import Path

from pydantic import BaseModel, Field

from autocut.exporter import ExportResult
from autocut.parser import CutSegment

_TIMECODE_RE = re.compile(r"^(\d{2,}):(\d{2}):(\d{2})[,.](\d{3})$")


class SubtitleError(Exception):
    """Error lanzado cuando un archivo SRT es inválido o no puede sincronizarse."""


class SubtitleCue(BaseModel):
    """Representa un bloque individual de subtítulo SRT."""

    index: int = Field(ge=1)
    start: float = Field(ge=0.0)
    end: float = Field(gt=0.0)
    text: str


def parse_srt_time(raw: str) -> float:
    """Convierte una marca de tiempo SRT ('HH:MM:SS,mmm') a segundos."""
    match = _TIMECODE_RE.match(raw.strip())
    if not match:
        raise SubtitleError(f"Marca de tiempo SRT inválida: '{raw}'")

    hours = int(match.group(1))
    minutes = int(match.group(2))
    seconds = int(match.group(3))
    millis = int(match.group(4))

    if minutes >= 60 or seconds >= 60:
        raise SubtitleError(f"Minutos o segundos fuera de rango en SRT: '{raw}'")

    return round(hours * 3600 + minutes * 60 + seconds + millis / 1000.0, 6)


def format_srt_time(seconds: float) -> str:
    """Formatea segundos a marca de tiempo SRT estándar ('HH:MM:SS,mmm')."""
    total_ms = round(max(0.0, seconds) * 1000)
    hours, rem_ms = divmod(total_ms, 3_600_000)
    minutes, rem_ms = divmod(rem_ms, 60_000)
    secs, millis = divmod(rem_ms, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def load_srt(srt_path: str | Path) -> list[SubtitleCue]:
    """Lee y valida un archivo .srt devolviendo su lista de bloques."""
    path = Path(srt_path)
    if not path.exists() or not path.is_file():
        raise SubtitleError(f"El archivo de subtítulos no existe: {path}")

    content = path.read_text(encoding="utf-8-sig").replace("\r\n", "\n").strip()
    if not content:
        raise SubtitleError(f"El archivo de subtítulos está vacío: {path}")

    raw_blocks = re.split(r"\n\s*\n", content)
    cues: list[SubtitleCue] = []

    for block_num, block in enumerate(raw_blocks, start=1):
        lines = [line.rstrip() for line in block.strip().split("\n")]
        if len(lines) < 3:
            raise SubtitleError(
                f"Bloque SRT incompleto en la entrada #{block_num} de {path.name}."
            )

        try:
            cue_index = int(lines[0].strip())
        except ValueError as exc:
            raise SubtitleError(
                f"Índice de subtítulo inválido '{lines[0]}' en {path.name}."
            ) from exc

        if "-->" not in lines[1]:
            raise SubtitleError(
                f"Separador '-->' ausente en bloque #{cue_index} de {path.name}."
            )

        start_str, end_str = lines[1].split("-->", maxsplit=1)
        start_sec = parse_srt_time(start_str)
        end_sec = parse_srt_time(end_str)

        if end_sec <= start_sec:
            raise SubtitleError(
                f"Tiempo final <= inicial en subtítulo #{cue_index} de {path.name}."
            )

        text = "\n".join(lines[2:]).strip()
        if not text:
            raise SubtitleError(
                f"Texto vacío en subtítulo #{cue_index} de {path.name}."
            )

        cues.append(
            SubtitleCue(index=cue_index, start=start_sec, end=end_sec, text=text)
        )

    return cues


def remap_subtitles_for_segments(
    cues: list[SubtitleCue],
    kept_segments: list[CutSegment],
    min_cue_duration: float = 0.02,
) -> list[SubtitleCue]:
    """Proyecta los subtítulos sobre una secuencia continua de segmentos conservados."""
    remapped: list[SubtitleCue] = []
    timeline_offset = 0.0

    for seg in kept_segments:
        seg_duration = seg.end - seg.start
        for cue in cues:
            if cue.end <= seg.start or cue.start >= seg.end:
                continue

            clipped_start = max(cue.start, seg.start)
            clipped_end = min(cue.end, seg.end)
            if clipped_end - clipped_start < min_cue_duration:
                continue

            new_start = round(timeline_offset + (clipped_start - seg.start), 3)
            new_end = round(timeline_offset + (clipped_end - seg.start), 3)

            if (
                remapped
                and remapped[-1].text == cue.text
                and abs(remapped[-1].end - new_start) <= 0.002
            ):
                remapped[-1].end = new_end
            else:
                remapped.append(
                    SubtitleCue(
                        index=len(remapped) + 1,
                        start=new_start,
                        end=new_end,
                        text=cue.text,
                    )
                )

        timeline_offset += seg_duration

    return remapped


def write_srt(cues: list[SubtitleCue], output_path: str | Path) -> Path:
    """Escribe una lista de bloques de subtítulos en formato SRT estándar."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    blocks: list[str] = []
    for idx, cue in enumerate(cues, start=1):
        time_line = f"{format_srt_time(cue.start)} --> {format_srt_time(cue.end)}"
        blocks.append(f"{idx}\n{time_line}\n{cue.text}")

    payload = ("\n\n".join(blocks) + "\n") if blocks else ""
    path.write_text(payload, encoding="utf-8")
    return path


def sync_subtitles_for_export(
    srt_path: str | Path,
    export_result: ExportResult,
) -> list[Path]:
    """Genera los archivos .srt sincronizados correspondientes a cada video exportado."""
    cues = load_srt(srt_path)
    generated_srts: list[Path] = []

    if export_result.mode == "extract":
        for video_file, segment in zip(
            export_result.output_files, export_result.kept_segments, strict=True
        ):
            clip_cues = remap_subtitles_for_segments(cues, [segment])
            out_srt = video_file.with_suffix(".srt")
            write_srt(clip_cues, out_srt)
            generated_srts.append(out_srt)
    else:
        assembled_video = export_result.output_files[0]
        synced_cues = remap_subtitles_for_segments(cues, export_result.kept_segments)
        out_srt = assembled_video.with_suffix(".srt")
        write_srt(synced_cues, out_srt)
        generated_srts.append(out_srt)

    return generated_srts
