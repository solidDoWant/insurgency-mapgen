from __future__ import annotations

from pathlib import Path

import pytest

from mapgen import cli
from mapgen.build.gateway import BaselineRequest, BuildOptions
from mapgen.build.models import BuildInput


@pytest.mark.parametrize("model", [BuildOptions, BaselineRequest])
def test_requests_default_to_three_fifteen_minute_rounds_at_time_scale_four(model: type) -> None:
    request = model(map_name="mg_x") if model is BuildOptions else model(map="ministry_coop")
    assert (request.rounds, request.round_minutes, request.timescale) == (3, 15, 4)


def test_build_input_defaults_match_the_requests() -> None:
    build = BuildInput(build_id="build-X", map_name="mg_x")
    assert (build.rounds, build.round_minutes, build.timescale) == (3, 15, 4)


def test_remote_build_command_defaults_to_three_fifteen_minute_rounds_at_time_scale_four() -> None:
    parsed = cli.build_parser().parse_args(["remote-build", "spec.yaml", "--out", str(Path("o"))])
    assert (parsed.rounds, parsed.round_minutes, parsed.timescale) == (3, 15, 4)


def test_remote_build_command_accepts_a_time_scale_of_sixteen_and_no_tickrate_by_default() -> None:
    parsed = cli.build_parser().parse_args(["remote-build", "spec.yaml", "--out", "o", "--timescale", "16"])
    assert (parsed.timescale, parsed.tickrate) == (16, None)


@pytest.mark.parametrize("value", ["0", "17"])
def test_remote_build_command_refuses_a_time_scale_outside_one_to_sixteen(value: str) -> None:
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["remote-build", "spec.yaml", "--out", "o", "--timescale", value])
