from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from autocut.ai_analyzer import ViralMomentItem
from autocut.parser import CutPlan, CutSegment, TimestampParseError
from autocut.ui import (
    build_plan_from_rows,
    build_timeline_html,
    moments_to_editor_rows,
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


def test_moments_to_editor_rows() -> None:
    plan = CutPlan(
        mode="extract",
        cuts=[CutSegment(start=1.5, end=4.25, label="hook_ia")],
    )
    moments = [
        ViralMomentItem(
            start=1.5, end=4.25, label="hook_ia", reason="Dato sorprendente"
        )
    ]
    rows, reasons = moments_to_editor_rows(plan, moments)
    assert rows == [{"start": "1.500", "end": "4.250", "label": "hook_ia"}]
    assert "Dato sorprendente" in reasons[0]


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
