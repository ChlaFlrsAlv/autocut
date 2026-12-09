from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from autocut.ai_analyzer import ViralMomentItem
from autocut.parser import CutPlan, CutSegment, TimestampParseError
from autocut.ui import (
    build_plan_from_rows,
    build_timeline_html,
    moments_to_editor_rows,
    run_youtube_viral_reels_pipeline,
)


def test_build_plan_from_rows_valid() -> None:
    rows = [
        {"start": "00:00:01.000", "end": "00:00:03.000", "label": "intro"},
        {"start": "", "end": "", "label": ""},
        {"start": "4.0", "end": "6.5", "label": None},
    ]
    plan = build_plan_from_rows(rows, mode="extract", max_duration=10.0)
    assert plan.mode == "extract"
    assert len(plan.cuts) == 2
    assert plan.cuts[0].label == "intro"
    assert plan.cuts[1].start == 4.0


def test_build_plan_from_rows_rejects_empty_or_overlap() -> None:
    with pytest.raises(TimestampParseError, match="al menos un intervalo"):
        build_plan_from_rows(
            [{"start": "", "end": ""}], mode="extract", max_duration=10.0
        )

    with pytest.raises(TimestampParseError, match="solapan"):
        build_plan_from_rows(
            [
                {"start": "00:00:01", "end": "00:00:04"},
                {"start": "00:00:03", "end": "00:00:05"},
            ],
            mode="remove",
            max_duration=10.0,
        )


def test_streamlit_ui_renders_cleanly() -> None:
    ui_path = Path(__file__).resolve().parents[1] / "src" / "autocut" / "ui.py"
    at = AppTest.from_file(ui_path).run()
    assert not at.exception


def test_moments_to_editor_rows_stays_synced_with_pruned_plan() -> None:
    plan = CutPlan(
        mode="extract",
        cuts=[
            CutSegment(start=0.0, end=2.0, label="hook_ia"),
            CutSegment(start=3.0, end=4.5, label="cierre_ia"),
        ],
    )
    moments = [
        ViralMomentItem(
            start=0.0, end=2.0, label="hook ia", reason="Dato sorprendente"
        ),
        ViralMomentItem(
            start=1.8, end=2.1, label="descartado", reason="Solapado y corto"
        ),
        ViralMomentItem(
            start=3.0, end=4.5, label="cierre ia", reason="Conclusión fuerte"
        ),
    ]
    rows, reasons = moments_to_editor_rows(plan, moments)
    assert len(rows) == 2
    assert len(reasons) == 2
    assert rows[0]["label"] == "hook_ia"
    assert "Dato sorprendente" in reasons[0]
    assert "Conclusión fuerte" in reasons[1]


def test_build_timeline_html_modes() -> None:
    empty_html = build_timeline_html(None, total_duration=10.0)
    assert "Define intervalos válidos" in empty_html

    extract_plan = CutPlan(
        mode="extract",
        cuts=[CutSegment(start=2.0, end=5.0, label="clip_a")],
    )
    extract_html = build_timeline_html(extract_plan, total_duration=10.0)
    assert "timeline-seg-extract" in extract_html
    assert "Salida: 3.00s" in extract_html

    remove_plan = CutPlan(
        mode="remove",
        cuts=[CutSegment(start=2.0, end=5.0, label="silencio")],
    )
    remove_html = build_timeline_html(remove_plan, total_duration=10.0)
    assert "timeline-seg-remove" in remove_html
    assert "Salida final: 7.00s" in remove_html


def test_run_youtube_viral_reels_pipeline(
    sample_video_with_audio: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    in_dir = tmp_path / "input"
    out_dir = tmp_path / "output"

    def _fake_download(url: str, output_dir: Path, force_download: bool = False):
        return sample_video_with_audio, "Video Demo YouTube"

    def _fake_detect(metadata, max_clips=3, target_seconds=30, model="", client=None):
        plan = CutPlan(
            mode="extract",
            cuts=[CutSegment(start=0.5, end=2.5, label="yt_hook")],
        )
        moments = [
            ViralMomentItem(
                start=0.5, end=2.5, label="yt_hook", reason="Gancho inicial"
            )
        ]
        return plan, moments

    monkeypatch.setattr("autocut.ui.download_youtube_video", _fake_download)
    monkeypatch.setattr("autocut.ui.detect_viral_moments", _fake_detect)

    meta, plan, moments, result = run_youtube_viral_reels_pipeline(
        url="https://www.youtube.com/watch?v=dQw4w9WgXcQ",
        input_dir=in_dir,
        output_dir=out_dir,
        max_clips=1,
        target_seconds=15,
    )
    assert meta.path == sample_video_with_audio
    assert len(plan.cuts) == 1
    assert len(moments) == 1
    assert result.vertical is True
    assert len(result.output_files) == 1
    assert result.output_files[0].exists()


def test_build_reels_zip_bytes(tmp_path: Path) -> None:
    import zipfile
    from io import BytesIO

    from autocut.ui import build_reels_zip_bytes

    f1 = tmp_path / "reel_01.mp4"
    f2 = tmp_path / "reel_02.mp4"
    f1.write_bytes(b"video_one")
    f2.write_bytes(b"video_two")

    zip_data = build_reels_zip_bytes([f1, f2])
    with zipfile.ZipFile(BytesIO(zip_data), "r") as zf:
        assert sorted(zf.namelist()) == ["reel_01.mp4", "reel_02.mp4"]
        assert zf.read("reel_01.mp4") == b"video_one"
