import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from autocut.cli import app

runner = CliRunner()


def test_cli_info_command(sample_video_with_audio: Path) -> None:
    result = runner.invoke(app, ["info", str(sample_video_with_audio)])
    assert result.exit_code == 0
    assert "640x360" in result.stdout
    assert "h264" in result.stdout


def test_cli_cut_with_inline_timestamps(
    sample_video_with_audio: Path, tmp_path: Path
) -> None:
    result = runner.invoke(
        app,
        [
            "cut",
            str(sample_video_with_audio),
            "--cut",
            "00:00:01.000-00:00:02.500=clip_prueba",
            "--output",
            str(tmp_path),
        ],
    )
    assert result.exit_code == 0
    assert "Exportación completada" in result.stdout
    assert (tmp_path / "sample_audio_01_clip_prueba.mp4").exists()


def test_cli_cut_with_json_file_remove_mode(
    sample_video_with_audio: Path, tmp_path: Path
) -> None:
    cuts_json = tmp_path / "cuts.json"
    cuts_json.write_text(
        json.dumps(
            {
                "mode": "remove",
                "cuts": [{"start": "00:00:01.000", "end": "00:00:02.000"}],
            }
        ),
        encoding="utf-8",
    )

    out_dir = tmp_path / "out"
    result = runner.invoke(
        app,
        [
            "cut",
            str(sample_video_with_audio),
            "--file",
            str(cuts_json),
            "--output",
            str(out_dir),
        ],
    )
    assert result.exit_code == 0
    assert (out_dir / "sample_audio_edited.mp4").exists()


def test_cli_cut_rejects_missing_or_conflicting_sources(
    sample_video_with_audio: Path,
) -> None:
    res_none = runner.invoke(app, ["cut", str(sample_video_with_audio)])
    assert res_none.exit_code == 1
    assert "exactamente una fuente" in res_none.stdout


def test_cli_cut_with_synchronized_srt(
    sample_video_with_audio: Path, tmp_path: Path
) -> None:
    srt_in = tmp_path / "dialogos.srt"
    srt_in.write_text(
        "1\n00:00:01,200 --> 00:00:02,200\nPrimer diálogo\n\n"
        "2\n00:00:03,500 --> 00:00:04,500\nSegundo diálogo\n",
        encoding="utf-8",
    )
    out_dir = tmp_path / "out_srt"
    result = runner.invoke(
        app,
        [
            "cut",
            str(sample_video_with_audio),
            "--cut",
            "00:00:02.500-00:00:03.200",
            "--mode",
            "remove",
            "--srt",
            str(srt_in),
            "--output",
            str(out_dir),
        ],
    )
    assert result.exit_code == 0
    assert (out_dir / "sample_audio_edited.mp4").exists()
    assert (out_dir / "sample_audio_edited.srt").exists()


def test_cli_cut_with_auto_viral(
    sample_video_with_audio: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from autocut.ai_analyzer import ViralMomentItem
    from autocut.parser import CutPlan, CutSegment

    def _fake_detect(metadata, max_clips=3, target_seconds=30, model="", client=None):
        plan = CutPlan(
            mode="extract",
            cuts=[CutSegment(start=1.0, end=3.0, label="gancho_ia")],
        )
        moments = [
            ViralMomentItem(
                start=1.0,
                end=3.0,
                label="gancho_ia",
                reason="Momento de máxima retención",
            )
        ]
        return plan, moments

    monkeypatch.setattr("autocut.cli.detect_viral_moments", _fake_detect)

    result = runner.invoke(
        app,
        [
            "cut",
            str(sample_video_with_audio),
            "--auto-viral",
            "--max-clips",
            "1",
            "--output",
            str(tmp_path),
        ],
    )
    assert result.exit_code == 0
    assert "gancho_ia" in result.stdout
    assert (tmp_path / "sample_audio_01_gancho_ia.mp4").exists()
