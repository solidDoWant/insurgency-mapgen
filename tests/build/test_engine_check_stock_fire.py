"""The engine check's ``stock_fire`` option: the stock-fire run, from the upload to the rows of measure.json."""

from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path

import pytest
from temporalio.testing import ActivityEnvironment

from mapgen.build import engine_check as ec
from mapgen.build.bot_settings import settings_text
from mapgen.build.gateway import read_engine_check_upload
from mapgen.build.models import EngineCheckInput, EngineCheckResult
from tests.build.test_engine_check_activity import BUILD, DONE, MAP, RUNS, STAMP, WEAPONS, _setup, _step
from tests.build.test_gateway import AUTH, ENGINE_REQUESTS, engine_check_files, finished, gateway, make_tar

WEAPON_TABLE = {"weapon_m4a1": "rifle", "weapon_m590": "shotgun"}
CELL = f"map={MAP} uid=2 light=dark range=1000 try=1"


def test_the_option_adds_one_run_with_a_bot_and_the_servers_bot_settings_and_leaves_the_others() -> None:
    plain = [run for lane in ec.plan(WEAPON_TABLE) for run in lane]
    runs = [run for lane in ec.plan(WEAPON_TABLE, stock_fire=True) for run in lane]
    assert [run for run in runs if run in plain] == plain
    added = [run for run in runs if run not in plain]
    assert [run.name for run in added] == ["stock-fire"]
    (run,) = added
    assert dict(run.convars) == {"mapgen_puppet_measure": "1", "mapgen_puppet_measure_steps": "stock_fire"}
    assert (run.puppets, run.bots) == (1, 1)
    assert run.start_commands()[-1] == "ins_bot_add_t2 1"
    assert run.files == (("addons/sourcemod/data/mapgen_bot_settings.txt", settings_text()),)
    assert run.name in ec.RUN_NAMES


def test_the_run_goes_on_the_lane_with_the_least_planned_time() -> None:
    plain = [ec.planned_seconds(lane, WEAPON_TABLE) for lane in ec.plan(WEAPON_TABLE)]
    lanes = ec.plan(WEAPON_TABLE, stock_fire=True)
    (chosen,) = [n for n, lane in enumerate(lanes) if any(run.name == "stock-fire" for run in lane)]
    assert plain[chosen] == min(plain)
    assert ec.planned_seconds(lanes[chosen], WEAPON_TABLE) > plain[chosen]


@pytest.mark.parametrize("kind", ["stock_fire", "stock_fire_shot", "stock_fire_hit"])
def test_a_stock_fire_line_counts_as_progress_so_the_long_step_is_not_timed_out(kind: str) -> None:
    progress = ec.RunProgress()
    assert progress.read(f"{STAMP} measure {kind} {CELL}", 5.0)
    assert progress.last_step_at is None


def test_the_rows_of_the_stock_fire_run_are_written_to_measure_json(tmp_path: Path) -> None:
    played = [
        f"{STAMP} measure stock_fire_setting map={MAP} uid=2 name=ins_bot_difficulty asked=1 value=1",
        f"{STAMP} measure stock_fire_shot {CELL} shot=1 t=1.250 angle=2.500 source=bullet",
        f"{STAMP} measure stock_fire_hit {CELL} hit=1 t=1.250 damage=9.0",
        f"{STAMP} measure stock_fire {CELL} weapon=weapon_akm distance=1000 watch=10.0 sight=0.800 shots=1 hits=1",
        _step("stock_fire", "none"),
        DONE,
    ]
    acts, folder = _setup(tmp_path, {**RUNS, "stock-fire": played})
    request = EngineCheckInput(build_id=BUILD, map_name=MAP, weapons=WEAPONS, stock_fire=True)
    result: EngineCheckResult = asyncio.run(ActivityEnvironment().run(acts.engine_check, request))
    assert result.status == "ok", result.errors
    assert "stock-fire" in {run.name for run in result.runs}
    document = json.loads((folder / "measure.json").read_text())
    assert {"stock_fire", "stock_fire_settings"} <= set(document)
    (row,) = document["stock_fire"]
    assert [one["value"] for one in document["stock_fire_settings"]] == [1.0]
    assert (row["light"], row["range"], row["first_shot"], row["hits_per_second"]) == ("dark", 1000, 1.25, 0.1)


def test_a_step_with_failed_tries_is_named_in_the_result_of_a_check_that_succeeds(tmp_path: Path) -> None:
    step = _step("stock_fire", "none").replace("status=ok reason=none", "status=failed reason=died")
    step = re.sub(r"tries=\d+ failed=\d+", "tries=60 failed=2", step)
    acts, _ = _setup(tmp_path, {**RUNS, "stock-fire": [step, DONE]})
    request = EngineCheckInput(build_id=BUILD, map_name=MAP, weapons=WEAPONS, stock_fire=True)
    result: EngineCheckResult = asyncio.run(ActivityEnvironment().run(acts.engine_check, request))
    assert result.status == "ok", result.errors
    assert result.failed_steps == ["stock_fire none: 2 of 60 tries failed, first reason died"]


@pytest.mark.parametrize("asked", [True, False])
def test_an_upload_asks_for_the_stock_fire_run_with_one_option(asked: bool) -> None:
    options = {"stock_fire": True} if asked else {}
    read, _, _ = read_engine_check_upload(make_tar(engine_check_files(**options)))
    assert read.stock_fire is asked


def test_the_gateway_hands_the_option_to_the_check_and_stores_it(tmp_path: Path) -> None:
    async def go() -> None:
        async with gateway(tmp_path) as (http, client):
            resp = await http.post("/engine-checks", data=make_tar(engine_check_files(stock_fire=True)), headers=AUTH)
            assert resp.status == 202, await resp.text()
            build_id = (await resp.json())["build_id"]
            assert json.loads((tmp_path / build_id / "request.json").read_text()).get("stock_fire") is True
            await finished(http, client, build_id)
            started = ENGINE_REQUESTS[build_id]
            assert started.stock_fire is True
            assert "stock_fire" in started.option_keys

    asyncio.run(go())
