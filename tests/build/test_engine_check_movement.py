"""The engine check's ``movement`` option: the movement run, from the upload to the rows of measure.json."""

from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path

import pytest
from srctools.vpk import VPK
from temporalio.exceptions import ApplicationError
from temporalio.testing import ActivityEnvironment

from mapgen.build import engine_check as ec
from mapgen.build.gateway import read_engine_check_upload
from mapgen.build.models import EngineCheckInput, EngineCheckResult
from tests.build.test_engine_check_activity import BUILD, DONE, MAP, RUNS, STAMP, WEAPONS, _setup, _step
from tests.build.test_engine_check_damage import theater_text
from tests.build.test_gateway import AUTH, ENGINE_REQUESTS, engine_check_files, finished, gateway, make_tar

SOURCEMOD = Path(__file__).resolve().parents[2] / "images" / "builder" / "sourcemod"
WEAPON_TABLE = {"weapon_m4a1": "rifle", "weapon_m590": "shotgun"}
GUNS = ["weapon_m4a1", "weapon_m1014"]


def test_the_option_adds_one_run_of_the_movement_step_on_the_shortest_lane_and_leaves_the_others() -> None:
    plain, lanes = ec.plan(WEAPON_TABLE), ec.plan(WEAPON_TABLE, movement=True)
    (chosen,) = [n for n, lane in enumerate(lanes) if lane != plain[n]]
    *before, run = lanes[chosen]
    assert before == plain[chosen]
    seconds = [ec.planned_seconds(lane, WEAPON_TABLE) for lane in plain]
    assert seconds[chosen] == min(seconds)
    assert ec.planned_seconds(lanes[chosen], WEAPON_TABLE) > seconds[chosen]
    assert run.name == "movement"
    assert run.name in ec.RUN_NAMES
    assert dict(run.convars) == {
        "mapgen_puppet_measure": "1",
        "mapgen_puppet_measure_steps": "movement",
        "mapgen_puppet_measure_movement": "weapon_m4a1,weapon_m1014",
    }
    # The runner that takes the hits is a second puppet.
    assert (run.puppets, run.bots) == (2, 0)
    source = (SOURCEMOD / "mapgen_movement.inc").read_text()
    assert re.findall(r'CreateConVar\("(\w+)"', source) == ["mapgen_puppet_measure_movement"]


def _theater(tmp_path: Path, guns: list[str]) -> None:
    archive = VPK(tmp_path / "server" / "insurgency" / "insurgency_misc_dir.vpk", mode="w")
    archive.add_file(
        "scripts/theaters/default_checkpoint.theater",
        theater_text(dict.fromkeys(guns, "ammo_a"), []).encode("latin-1"),
    )
    archive.write_dirfile()


def _request(weapons: dict[str, str]) -> EngineCheckInput:
    return EngineCheckInput(build_id=BUILD, map_name=MAP, weapons=weapons, movement=True)


def test_the_rows_of_the_movement_run_are_written_to_measure_json(tmp_path: Path) -> None:
    names = f"map={MAP} uid=2 weapon=weapon_m4a1 case=sights try=0"
    where = "x=0 y=0 z=8 vx=0 vy=102 vz=0 stance=0 sights=1 reload=0 clip=30"
    ticks = [f"{STAMP} measure move {names} phase=sights t={n / 64:.4f} {where}" for n in range(32)]
    played = [*ticks, f"{STAMP} measure move_end {names}", _step("movement", "weapon_m4a1"), DONE]
    acts, folder = _setup(tmp_path, {**RUNS, "movement": played})
    _theater(tmp_path, [*WEAPONS, *GUNS])
    result: EngineCheckResult = asyncio.run(ActivityEnvironment().run(acts.engine_check, _request(WEAPONS)))
    assert result.status == "ok", result.errors
    assert "movement" in {run.name for run in result.runs}
    (row,) = json.loads((folder / "measure.json").read_text())["movement"]
    assert (row["case"], row["end_speed"]["median"], row["sights"]["values"]) == ("sights", 102.0, [1])


@pytest.mark.parametrize("missing", GUNS)
def test_a_theater_without_a_gun_of_the_run_stops_the_check_before_any_run(tmp_path: Path, missing: str) -> None:
    acts, _ = _setup(tmp_path, dict(RUNS))
    table = {name: kind for name, kind in WEAPONS.items() if name != missing}
    _theater(tmp_path, [name for name in [*table, *GUNS] if name != missing])
    with pytest.raises(ApplicationError, match=f"needs {missing}: not in the theater") as raised:
        asyncio.run(ActivityEnvironment().run(acts.engine_check, _request(table)))
    assert raised.value.non_retryable
    assert not (tmp_path / "seen.jsonl").exists()


def test_a_server_without_a_theater_stops_the_check_before_any_run(tmp_path: Path) -> None:
    acts, _ = _setup(tmp_path, dict(RUNS))
    with pytest.raises(ApplicationError, match="the movement run needs the server's theater") as raised:
        asyncio.run(ActivityEnvironment().run(acts.engine_check, _request(WEAPONS)))
    assert raised.value.non_retryable
    assert not (tmp_path / "seen.jsonl").exists()


@pytest.mark.parametrize("asked", [True, False])
def test_an_upload_asks_for_the_movement_run_with_one_option(asked: bool) -> None:
    options = {"movement": True} if asked else {}
    read, _, _ = read_engine_check_upload(make_tar(engine_check_files(**options)))
    assert read.movement is asked


def test_the_gateway_hands_the_option_to_the_check_and_stores_it(tmp_path: Path) -> None:
    async def go() -> None:
        async with gateway(tmp_path) as (http, client):
            resp = await http.post("/engine-checks", data=make_tar(engine_check_files(movement=True)), headers=AUTH)
            assert resp.status == 202, await resp.text()
            build_id = (await resp.json())["build_id"]
            assert json.loads((tmp_path / build_id / "request.json").read_text())["movement"] is True
            await finished(http, client, build_id)
            started = ENGINE_REQUESTS[build_id]
            assert started.movement is True
            assert "movement" in started.option_keys

    asyncio.run(go())
