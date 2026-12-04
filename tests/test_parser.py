from pathlib import Path

import pytest

from autocut.parser import (
    TimestampParseError,
    load_cuts_file,
    parse_cli_cuts,
    parse_timestamp,
)


def test_parse_timestamp_formats() -> None:
    assert parse_timestamp("00:00:02.500") == 2.5
    assert parse_timestamp("01:02:03.250") == 3723.25
    assert parse_timestamp("02:15") == 135.0
    assert parse_timestamp("45.75") == 45.75
    assert parse_timestamp(10) == 10.0


@pytest.mark.parametrize("bad_value", ["-5", "-00:00:02", "00:75:00", "00:00:65", "abc", ""])
def test_parse_timestamp_rejects_invalid(bad_value: str) -> None:
    with pytest.raises(TimestampParseError):
        parse_timestamp(bad_value)


def test_cli_cuts_valid_with_labels() -> None:
    plan = parse_cli_cuts(
        ["00:00:01.000-00:00:03.000=intro", "3.5-5.0"],
        mode="extract",
        max_duration=5.0,
    )
    assert plan.mode == "extract"
    assert len(plan.cuts) == 2
    assert plan.cuts[0].start == 1.0
    assert plan.cuts[0].end == 3.0
    assert plan.cuts[0].label == "intro"
    assert plan.cuts[1].label is None


@pytest.mark.parametrize(
    ("cuts", "expected_msg"),
    [
        (["00:00:04-00:00:02"], "mayor al inicial"),
        (["00:00:02-00:00:02"], "mayor al inicial"),
        (["00:00:01-00:00:03", "00:00:01-00:00:03"], "duplicado"),
        (["00:00:04-00:00:05", "00:00:01-00:00:02"], "desordenados"),
        (["00:00:01-00:00:04", "00:00:03-00:00:05"], "solapan"),
        (["00:00:01-00:00:06"], "excede la duración"),
    ],
)
def test_cli_cuts_validation_errors(cuts: list[str], expected_msg: str) -> None:
    with pytest.raises(TimestampParseError, match=expected_msg):
        parse_cli_cuts(cuts, max_duration=5.0)


def test_load_example_json_and_csv() -> None:
    json_plan = load_cuts_file(Path("examples/cuts.example.json"), max_duration=30.0)
    csv_plan = load_cuts_file(Path("examples/cuts.example.csv"), max_duration=30.0)

    assert json_plan.mode == "extract"
    assert len(json_plan.cuts) == 2
    assert json_plan.cuts[0].label == "intro"
    assert csv_plan.cuts == json_plan.cuts
