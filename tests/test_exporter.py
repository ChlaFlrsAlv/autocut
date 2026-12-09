from pathlib import Path

import pytest

from autocut.engine import FFmpegExecutionError, cut_segment
from autocut.exporter import ExportError, export_cuts
from autocut.parser import parse_cli_cuts
from autocut.video_info import inspect_video


def test_export_extract_clips_with_audio(
    sample_video_with_audio: Path, tmp_path: Path
) -> None:
    meta = inspect_video(sample_video_with_audio)
    plan = parse_cli_cuts(
        ["00:00:00.500-00:00:02.000=intro", "00:00:03.000-00:00:04.500=cierre!"],
        mode="extract",
        max_duration=meta.duration,
    )

    result = export_cuts(meta, plan, output_dir=tmp_path)

    assert result.mode == "extract"
    assert len(result.output_files) == 2
    assert result.output_files[0].name == "sample_audio_01_intro.mp4"
    assert result.output_files[1].name == "sample_audio_02_cierre.mp4"

    clip1_meta = inspect_video(result.output_files[0])
    clip2_meta = inspect_video(result.output_files[1])
    assert clip1_meta.duration == pytest.approx(1.5, abs=0.15)
    assert clip2_meta.duration == pytest.approx(1.5, abs=0.15)
    assert clip1_meta.has_audio is True


def test_export_remove_and_assemble_video(
    sample_video_with_audio: Path, tmp_path: Path
) -> None:
    meta = inspect_video(sample_video_with_audio)
    # Video de 5.0s -> eliminamos [1.0s - 3.0s] (2.0s) -> debe quedar ~3.0s
    plan = parse_cli_cuts(
        ["00:00:01.000-00:00:03.000"],
        mode="remove",
        max_duration=meta.duration,
    )

    result = export_cuts(meta, plan, output_dir=tmp_path)

    assert result.mode == "remove"
    assert len(result.output_files) == 1
    assert len(result.kept_segments) == 2

    edited_meta = inspect_video(result.output_files[0])
    assert edited_meta.duration == pytest.approx(3.0, abs=0.2)
    assert edited_meta.has_audio is True


def test_export_silent_video_and_fast_mode(
    sample_video_no_audio: Path, tmp_path: Path
) -> None:
    meta = inspect_video(sample_video_no_audio)
    plan = parse_cli_cuts(["00:00:01.000-00:00:03.000"], mode="extract")

    result = export_cuts(meta, plan, output_dir=tmp_path, fast=True)

    assert result.fast_mode is True
    clip_meta = inspect_video(result.output_files[0])
    assert clip_meta.has_audio is False
    assert clip_meta.duration == pytest.approx(2.0, abs=0.4)


def test_export_rejects_removing_entire_video(
    sample_video_no_audio: Path, tmp_path: Path
) -> None:
    meta = inspect_video(sample_video_no_audio)
    plan = parse_cli_cuts(["00:00:00.000-00:00:04.000"], mode="remove")

    with pytest.raises(ExportError, match="No quedan segmentos"):
        export_cuts(meta, plan, output_dir=tmp_path)


def test_engine_raises_on_corrupted_input(tmp_path: Path) -> None:
    corrupted = tmp_path / "roto.mp4"
    corrupted.write_text("flujo invalido", encoding="utf-8")

    with pytest.raises(FFmpegExecutionError, match="Fallo al recortar"):
        cut_segment(
            input_path=corrupted,
            output_path=tmp_path / "out.mp4",
            start=0.0,
            end=1.0,
            has_audio=False,
        )


def test_export_defaults_to_vertical_9_16_reels(
    sample_video_with_audio: Path, tmp_path: Path
) -> None:
    meta = inspect_video(sample_video_with_audio)
    plan = parse_cli_cuts(["00:00:00.500-00:00:02.500=reel_test"], mode="extract")

    result = export_cuts(meta, plan, output_dir=tmp_path)
    assert result.vertical is True
    clip_meta = inspect_video(result.output_files[0])
    assert clip_meta.width == 1080
    assert clip_meta.height == 1920


def test_export_vertical_crop_style_option(
    sample_video_with_audio: Path, tmp_path: Path
) -> None:
    meta = inspect_video(sample_video_with_audio)
    plan = parse_cli_cuts(["00:00:00.500-00:00:02.000=crop_test"], mode="extract")

    result = export_cuts(
        meta, plan, output_dir=tmp_path, vertical=True, vertical_style="crop"
    )
    assert result.vertical_style == "crop"
    clip_meta = inspect_video(result.output_files[0])
    assert clip_meta.width == 1080
    assert clip_meta.height == 1920
