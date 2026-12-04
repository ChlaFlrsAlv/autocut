import subprocess
from pathlib import Path

import pytest


@pytest.fixture(scope="session")
def sample_video_with_audio(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Genera un video sintético MP4 de 5s (640x360, 30fps) con pista de audio."""
    output_dir = tmp_path_factory.mktemp("media_audio")
    video_path = output_dir / "sample_audio.mp4"
    cmd = [
        "ffmpeg",
        "-y",
        "-f",
        "lavfi",
        "-i",
        "testsrc=duration=5:size=640x360:rate=30",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:duration=5",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-shortest",
        str(video_path),
    ]
    subprocess.run(cmd, capture_output=True, check=True)
    return video_path


@pytest.fixture(scope="session")
def sample_video_no_audio(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Genera un video sintético MP4 de 4s (640x360, 24fps) sin pista de audio."""
    output_dir = tmp_path_factory.mktemp("media_silent")
    video_path = output_dir / "sample_silent.mp4"
    cmd = [
        "ffmpeg",
        "-y",
        "-f",
        "lavfi",
        "-i",
        "testsrc=duration=4:size=640x360:rate=24",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        str(video_path),
    ]
    subprocess.run(cmd, capture_output=True, check=True)
    return video_path
