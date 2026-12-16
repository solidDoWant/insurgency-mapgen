"""The engine check's ``light_rounds`` option: the rounds of light tries the light run plays."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest
from temporalio.testing import ActivityEnvironment

from mapgen.build import engine_check as ec
from mapgen.build.gateway import UploadError, read_engine_check_upload
from mapgen.build.models import EngineCheckInput
from tests.build.test_engine_check_activity import BUILD, MAP, RUNS, WEAPONS, _seen, _setup
from tests.build.test_gateway import engine_check_files, make_tar

WEAPON_TABLE = {"weapon_m4a1": "rifle", "weapon_m590": "shotgun"}
ROUNDS_CVAR = "mapgen_puppet_measure_light_rounds"


def _lights(lanes: list[list[ec.EngineRun]]) -> list[ec.EngineRun]:
    return sorted(
        (run for lane in lanes for run in lane if run.name.split("-")[0] == ec.LIGHT_RUN), key=lambda run: run.name
    )


def _light(lanes: list[list[ec.EngineRun]]) -> ec.EngineRun:
    [light] = _lights(lanes)
    return light


@pytest.mark.parametrize("rounds", [1, 30])
def test_an_engine_check_upload_accepts_light_rounds_from_one_to_thirty(rounds: int) -> None:
    options, _, _ = read_engine_check_upload(make_tar(engine_check_files(light_rounds=rounds)))
    assert options.light_rounds == rounds


@pytest.mark.parametrize("rounds", [0, 31, -1, "3", 3.0, True])
def test_an_engine_check_upload_refuses_light_rounds_outside_one_to_thirty_or_not_a_whole_number(
    rounds: object,
) -> None:
    with pytest.raises(UploadError):
        read_engine_check_upload(make_tar(engine_check_files(light_rounds=rounds)))


def test_an_engine_check_upload_without_light_rounds_leaves_the_plugins_default() -> None:
    options, _, _ = read_engine_check_upload(make_tar(engine_check_files()))
    assert options.light_rounds is None
    assert ROUNDS_CVAR not in dict(_light(ec.plan(WEAPON_TABLE)).convars)


def test_ten_light_rounds_are_one_run_that_sets_the_plugins_rounds_and_plans_their_time() -> None:
    plain = _light(ec.plan(WEAPON_TABLE))
    ten = _light(ec.plan(WEAPON_TABLE, light_rounds=10))
    assert ten.name == ec.LIGHT_RUN
    assert dict(ten.convars) == {**dict(plain.convars), ROUNDS_CVAR: "10"}
    # The plugin's default of 3 rounds is what LIGHT_SECONDS plans for.
    assert ec.planned_seconds([ten], WEAPON_TABLE) - ec.RUN_START_SECONDS == pytest.approx(10 / 3 * ec.LIGHT_SECONDS)
    assert ec.planned_seconds([plain], WEAPON_TABLE) - ec.RUN_START_SECONDS == ec.LIGHT_SECONDS


@pytest.mark.parametrize(
    ("rounds", "split"),
    [(11, {"light": "6", "light-2": "5"}), (30, {"light": "10", "light-2": "10", "light-3": "10"})],
)
def test_more_than_ten_light_rounds_are_split_into_runs_of_at_most_ten(rounds: int, split: dict[str, str]) -> None:
    # One run of 30 rounds could outlast the worker's limit of a run and the plugin's measurement round.
    lanes = ec.plan(WEAPON_TABLE, light_rounds=rounds)
    lights = _lights(lanes)
    assert {run.name: dict(run.convars)[ROUNDS_CVAR] for run in lights} == split
    assert all(run.bots == ec.LIGHT_BOTS for run in lights)
    assert {run.name for run in lights} <= set(ec.RUN_NAMES)
    planned = sum(ec.planned_seconds([run], WEAPON_TABLE) - ec.RUN_START_SECONDS for run in lights)
    assert planned == pytest.approx(rounds / 3 * ec.LIGHT_SECONDS)


@pytest.mark.parametrize("rounds", [0, 31])
def test_a_plan_with_light_rounds_outside_one_to_thirty_is_refused(rounds: int) -> None:
    with pytest.raises(ec.EngineCheckError, match="light rounds"):
        ec.plan(WEAPON_TABLE, light_rounds=rounds)


def test_a_light_try_counts_as_progress_so_a_long_light_step_is_not_timed_out() -> None:
    progress = ec.RunProgress()
    light = (
        "L 12/09/2026 - 12:00:00: mapgen_puppet measure light map=m uid=2 area=dark station=far "
        "distance=2400 watch=20.0 seconds=-1.000"
    )
    assert progress.read(light, 5.0)
    assert progress.last_step_at is None


def test_the_light_rounds_of_a_request_reach_the_light_runs_settings(tmp_path: Path) -> None:
    acts, _ = _setup(tmp_path, dict(RUNS))
    request = EngineCheckInput(build_id=BUILD, map_name=MAP, weapons=WEAPONS, light_rounds=30)
    asyncio.run(ActivityEnvironment().run(acts.engine_check, request))
    seen = _seen(tmp_path)
    # The stand-in server names every light run "light".
    lights = [entry["cfg"] for entry in seen if entry["run"] == ec.LIGHT_RUN]
    assert len(lights) == 3
    assert all(f'{ROUNDS_CVAR} "10"' in cfg for cfg in lights)
    assert not [entry for entry in seen if ROUNDS_CVAR in entry["cfg"] and entry["run"] != ec.LIGHT_RUN]


@pytest.mark.parametrize("kind", ["launcher_tick", "launcher_event", "launcher_shot"])
def test_a_launcher_line_counts_as_progress_so_a_long_launcher_step_is_not_timed_out(kind: str) -> None:
    progress = ec.RunProgress()
    line = f"L 12/09/2026 - 12:00:00: mapgen_puppet measure {kind} map=m uid=2 weapon=grenade_m79 try=flight"
    assert progress.read(line, 5.0)
    assert progress.last_step_at is None
