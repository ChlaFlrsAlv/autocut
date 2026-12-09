from pathlib import Path
from typing import Any, Self

import pytest

from autocut.downloader import (
    DownloadError,
    download_youtube_video,
    extract_youtube_video_id,
)


@pytest.mark.parametrize(
    ("url", "expected_id"),
    [
        ("https://www.youtube.com/watch?v=dQw4w9WgXcQ", "dQw4w9WgXcQ"),
        ("https://youtu.be/dQw4w9WgXcQ?t=42", "dQw4w9WgXcQ"),
        ("https://www.youtube.com/shorts/abc123XYZ_-", "abc123XYZ_-"),
        ("https://m.youtube.com/watch?v=9bZkp7q19f0&list=PL123", "9bZkp7q19f0"),
    ],
)
def test_extract_youtube_video_id_valid(url: str, expected_id: str) -> None:
    assert extract_youtube_video_id(url) == expected_id


@pytest.mark.parametrize(
    "bad_url",
    [
        "",
        "https://vimeo.com/123456",
        "https://www.youtube.com/watch?v=corto",
        "https://www.youtube.com/channel/UC12345",
    ],
)
def test_extract_youtube_video_id_rejects_invalid(bad_url: str) -> None:
    with pytest.raises(DownloadError):
        extract_youtube_video_id(bad_url)


class _FakeYoutubeDL:
    def __init__(self, opts: dict[str, Any], target_file: Path) -> None:
        self.opts = opts
        self.target_file = target_file
        self.calls = 0

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def extract_info(self, url: str, download: bool = True) -> dict[str, Any]:
        self.calls += 1
        self.target_file.parent.mkdir(parents=True, exist_ok=True)
        self.target_file.write_bytes(b"fake_mp4_binary_content")
        return {"id": "dQw4w9WgXcQ", "title": "Video Demo Viral", "ext": "mp4"}

    def prepare_filename(self, info: dict[str, Any]) -> str:
        return str(self.target_file)


def test_download_youtube_video_and_cache(tmp_path: Path) -> None:
    expected_mp4 = tmp_path / "yt_dQw4w9WgXcQ_Video_Demo_Viral.mp4"
    fake_instance = _FakeYoutubeDL({}, expected_mp4)

    path1, title1 = download_youtube_video(
        "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
        output_dir=tmp_path,
        ydl_factory=lambda opts: fake_instance,
    )
    assert path1 == expected_mp4
    assert title1 == "Video Demo Viral"
    assert fake_instance.calls == 1

    # Segunda llamada debe reutilizar la caché local sin invocar yt-dlp de nuevo
    path2, title2 = download_youtube_video(
        "https://youtu.be/dQw4w9WgXcQ",
        output_dir=tmp_path,
        ydl_factory=lambda opts: fake_instance,
    )
    assert path2 == expected_mp4
    assert "Video Demo Viral" in title2
    assert fake_instance.calls == 1
