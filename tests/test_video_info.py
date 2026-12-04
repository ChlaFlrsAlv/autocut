from pathlib import Path

import pytest

from autocut.video_info import VideoInspectionError, inspect_video


def test_inspect_video_with_audio(sample_video_with_audio: Path) -> None:
    meta = inspect_video(sample_video_with_audio)

    assert meta.duration == pytest.approx(5.0, abs=0.1)
    assert meta.fps == pytest.approx(30.0, abs=0.1)
    assert meta.width == 640
    assert meta.height == 360
    assert meta.video_codec == "h264"
    assert meta.has_audio is True
    assert meta.audio_codec == "aac"


def test_inspect_video_without_audio(sample_video_no_audio: Path) -> None:
    meta = inspect_video(sample_video_no_audio)

    assert meta.duration == pytest.approx(4.0, abs=0.1)
    assert meta.fps == pytest.approx(24.0, abs=0.1)
    assert meta.has_audio is False
    assert meta.audio_codec is None


def test_inspect_nonexistent_file(tmp_path: Path) -> None:
    missing = tmp_path / "no_existe.mp4"
    with pytest.raises(VideoInspectionError, match="no existe"):
        inspect_video(missing)


def test_inspect_corrupted_file(tmp_path: Path) -> None:
    fake_video = tmp_path / "corrupto.mp4"
    fake_video.write_text("esto no es un flujo multimedia", encoding="utf-8")
    with pytest.raises(VideoInspectionError, match="dañado"):
        inspect_video(fake_video)
