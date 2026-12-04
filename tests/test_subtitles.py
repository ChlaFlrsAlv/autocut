from pathlib import Path

import pytest

from autocut.exporter import ExportResult
from autocut.parser import CutSegment
from autocut.subtitles import (
    SubtitleError,
    format_srt_time,
    load_srt,
    parse_srt_time,
    remap_subtitles_for_segments,
    sync_subtitles_for_export,
)

SAMPLE_SRT = """1
00:00:01,000 --> 00:00:03,000
Hola y bienvenidos a AutoCut

2
00:00:04,500 --> 00:00:07,500
Este segmento será eliminado en modo remove

3
00:00:09,000 --> 00:00:12,000
Continuamos después del corte sin desfase
"""


def test_srt_time_conversion() -> None:
    assert parse_srt_time("01:02:03,450") == 3723.45
    assert format_srt_time(3723.45) == "01:02:03,450"
    assert format_srt_time(1.9999) == "00:00:02,000"


def test_load_srt_and_remap_remove_mode(tmp_path: Path) -> None:
    srt_file = tmp_path / "video.srt"
    srt_file.write_text(SAMPLE_SRT, encoding="utf-8")

    cues = load_srt(srt_file)
    assert len(cues) == 3

    # Simulamos eliminar [00:04 - 00:08] (4s): sobreviven [0, 4] y [8, 15]
    kept = [
        CutSegment(start=0.0, end=4.0),
        CutSegment(start=8.0, end=15.0),
    ]
    remapped = remap_subtitles_for_segments(cues, kept)

    assert len(remapped) == 2
    assert remapped[0].start == 1.0
    assert remapped[0].end == 3.0
    # El tercer subtítulo (9s..12s) debe desplazarse -4s -> (5s..8s)
    assert remapped[1].index == 2
    assert remapped[1].start == 5.0
    assert remapped[1].end == 8.0


def test_remap_clips_boundary_and_merges_split_cue(tmp_path: Path) -> None:
    srt_file = tmp_path / "continuo.srt"
    srt_file.write_text(
        "1\n00:00:01,000 --> 00:00:05,000\nFrase larga\n", encoding="utf-8"
    )
    cues = load_srt(srt_file)

    # Eliminamos [2.0, 3.0] -> quedan [0.0, 2.0] y [3.0, 6.0]
    kept = [CutSegment(start=0.0, end=2.0), CutSegment(start=3.0, end=6.0)]
    remapped = remap_subtitles_for_segments(cues, kept)

    assert len(remapped) == 1
    assert remapped[0].start == 1.0
    assert remapped[0].end == 4.0
    assert remapped[0].text == "Frase larga"


def test_sync_subtitles_extract_mode(tmp_path: Path) -> None:
    srt_file = tmp_path / "source.srt"
    srt_file.write_text(SAMPLE_SRT, encoding="utf-8")

    clip1 = tmp_path / "clip_01.mp4"
    clip2 = tmp_path / "clip_02.mp4"
    result = ExportResult(
        mode="extract",
        output_files=[clip1, clip2],
        kept_segments=[
            CutSegment(start=0.5, end=3.5),
            CutSegment(start=8.5, end=12.5),
        ],
        fast_mode=False,
    )

    generated = sync_subtitles_for_export(srt_file, result)
    assert len(generated) == 2
    assert generated[0] == tmp_path / "clip_01.srt"
    assert generated[1] == tmp_path / "clip_02.srt"

    cues_clip2 = load_srt(generated[1])
    assert len(cues_clip2) == 1
    assert cues_clip2[0].start == 0.5
    assert cues_clip2[0].end == 3.5


def test_load_srt_rejects_malformed(tmp_path: Path) -> None:
    bad_srt = tmp_path / "bad.srt"
    bad_srt.write_text("1\n00:00:05,000 --> 00:00:02,000\nInvertido\n", encoding="utf-8")
    with pytest.raises(SubtitleError, match="Tiempo final <= inicial"):
        load_srt(bad_srt)
