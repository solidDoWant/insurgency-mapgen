"""The engine check's ``bot_fire`` option: the bot-fire run, from the upload to the rows of measure.json."""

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
from mapgen.build.bot_settings import BOT_SETTINGS
from mapgen.build.gateway import read_engine_check_upload
from mapgen.build.models import EngineCheckInput, EngineCheckResult
from tests.build.test_engine_check_activity import BUILD, DONE, MAP, RUNS, STAMP, WEAPONS, _setup, _step
from tests.build.test_engine_check_damage import theater_text
from tests.build.test_gateway import AUTH, ENGINE_REQUESTS, engine_check_files, finished, gateway, make_tar

SOURCEMOD = Path(__file__).resolve().parents[2] / "images" / "builder" / "sourcemod"
WEAPON_TABLE = {"weapon_m4a1": "rifle", "weapon_m590": "shotgun"}
GUN = "weapon_akm"
CASE = f"{STAMP} measure bot_fire map={MAP} uid=2 weapon={GUN} difficulty=1 distance=1000 level=50 round=1 watch=60.0"
SEEN = "stand=10 crouch=30 prone=0 reloads=0 others=0 eyes=1000 moved=0.4 level_low=49.60 level_high=50.00"


def test_the_option_adds_one_run_with_one_stock_bot_and_leaves_the_others() -> None:
    plain = [run for lane in ec.plan(WEAPON_TABLE) for run in lane]
    runs = [run for lane in ec.plan(WEAPON_TABLE, bot_fire=True) for run in lane]
    assert [run for run in runs if run in plain] == plain
    (run,) = [run for run in runs if run not in plain]
    assert run.name == "bot-fire"
    assert dict(run.convars) == {
        "mapgen_puppet_measure": "1",
        "mapgen_puppet_measure_steps": "bot_fire",
        "mapgen_puppet_measure_bot_fire": "weapon_akm",
        "mapgen_puppet_measure_bot_fire_difficulty": "1",
    }
    assert run.puppets == 1
    assert run.start_commands()[-1] == "ins_bot_add_t2 1"
    assert run.name in ec.RUN_NAMES
    source = "".join(path.read_text() for path in SOURCEMOD.glob("*.inc"))
    created = set(re.findall(r'CreateConVar\("(\w+)"', source))
    assert set(dict(run.convars)) - {"mapgen_puppet_measure"} <= created


def test_the_run_gives_the_bot_the_settings_of_our_servers() -> None:
    files = dict(ec.bot_fire_run().files)
    assert list(files) == ["addons/sourcemod/data/mapgen_bot_settings.txt"]
    (text,) = files.values()
    settings = dict(line.split(" ") for line in text.splitlines())
    assert len(settings) == len(text.splitlines())
    # The servers' values, not the game's defaults (50, 120, 9, 0.2, 0.8, 0.08, 1, 0.8 and 7).
    expected = {
        "bot_attack_aimpenalty_amt_close": "25",
        "bot_attack_aimpenalty_amt_far": "45",
        "bot_attack_aimpenalty_time_far": "8",
        "bot_attack_burst_mintime": "1",
        "bot_attack_burst_maxtime": "3",
        "bot_vis_recognizetime_base": "0.8",
        "bot_attackdelay_base": "0.75",
        "bot_recoil_multiplier": "0.3",
        "ins_bot_arousal_suppression_max": "12",
    }
    assert {name: settings.get(name) for name in expected} == expected
    # The rest of the table that the stock-fire run plays, too: the damage of the bots stays at the game's own value,
    # and the run gives the difficulty in its own cvar.
    assert set(dict(BOT_SETTINGS)) - set(settings) == {"bot_damage", "ins_bot_difficulty"}
    assert settings.items() <= dict(BOT_SETTINGS).items()
    assert str(ec.BOT_FIRE_DIFFICULTY) == dict(BOT_SETTINGS)["ins_bot_difficulty"]


def test_the_run_goes_after_the_ammunition_run_on_the_lane_with_the_least_planned_time() -> None:
    before = ec.plan(WEAPON_TABLE, ammo=True)
    planned = [ec.planned_seconds(lane, WEAPON_TABLE) for lane in before]
    lanes = ec.plan(WEAPON_TABLE, ammo=True, bot_fire=True)
    (chosen,) = [n for n, lane in enumerate(lanes) if any(run.name == "bot-fire" for run in lane)]
    assert planned[chosen] == min(planned)
    assert lanes[chosen][:-1] == before[chosen]
    # The settle, rest and watch of 18 tries at the check's timescale, and the start of the server.
    added = ec.planned_seconds(lanes[chosen], WEAPON_TABLE) - planned[chosen]
    assert added >= 18 * (2 + 32 + 60) / ec.TIMESCALE


def test_each_try_counts_as_progress_so_the_long_step_does_not_time_out() -> None:
    progress = ec.RunProgress()
    assert progress.read(f"{CASE} shots=0 hits=0 first=-1.000 {SEEN}", 1.0)
    assert not progress.read(f"{STAMP} measure_bot uid=2 bot=3 team=3 alive=1", 2.0)


def _theater(tmp_path: Path, guns: list[str]) -> None:
    archive = VPK(tmp_path / "server" / "insurgency" / "insurgency_misc_dir.vpk", mode="w")
    text = theater_text(dict.fromkeys([*WEAPONS, *guns], "ammo_a"), [])
    archive.add_file("scripts/theaters/default_checkpoint.theater", text.encode("latin-1"))
    archive.write_dirfile()


def _request() -> EngineCheckInput:
    return EngineCheckInput(build_id=BUILD, map_name=MAP, weapons=WEAPONS, bot_fire=True)


def test_the_rows_of_the_run_are_written_to_measure_json(tmp_path: Path) -> None:
    played = [
        f"{STAMP} measure bot_setting map={MAP} uid=2 name=bot_recoil_multiplier asked=0.3 value=0.3",
        f"{STAMP} measure bot_shot map={MAP} uid=2 shot=1 seconds=2.000",
        f"{STAMP} measure bot_shot map={MAP} uid=2 shot=2 seconds=2.100",
        f"{CASE} shots=2 hits=1 first=2.000 {SEEN}",
        _step("bot_fire", GUN),
        DONE,
    ]
    acts, folder = _setup(tmp_path, {**RUNS, "bot-fire": played})
    _theater(tmp_path, [GUN])
    result: EngineCheckResult = asyncio.run(ActivityEnvironment().run(acts.engine_check, _request()))
    assert result.status == "ok", result.errors
    document = json.loads((folder / "measure.json").read_text())
    assert document.get("bot_fire_settings") == [{"name": "bot_recoil_multiplier", "asked": 0.3, "value": 0.3}]
    (row,) = document["bot_fire"]
    assert (row["difficulty"], row["distance"], row["level"], row["shots"], row["hit_share"]) == (1, 1000, 50, 2, 0.5)
    assert row["stance"] == {"stand": 0.25, "crouch": 0.75, "prone": 0.0}


@pytest.mark.parametrize(
    ("guns", "message"),
    [([], f"the bot-fire run needs {GUN}: not in the theater"), (None, "the bot-fire run needs the server's theater")],
)
def test_a_server_without_the_gun_or_a_theater_stops_the_check_before_any_run(
    tmp_path: Path, guns: list[str] | None, message: str
) -> None:
    acts, _ = _setup(tmp_path, dict(RUNS))
    if guns is not None:
        _theater(tmp_path, guns)
    with pytest.raises(ApplicationError, match=message) as raised:
        asyncio.run(ActivityEnvironment().run(acts.engine_check, _request()))
    assert raised.value.non_retryable
    assert not (tmp_path / "seen.jsonl").exists()


def test_the_gateway_hands_the_option_to_the_check_and_stores_it(tmp_path: Path) -> None:
    read, _, _ = read_engine_check_upload(make_tar(engine_check_files()))
    assert read.bot_fire is False

    async def go() -> None:
        async with gateway(tmp_path) as (http, client):
            resp = await http.post("/engine-checks", data=make_tar(engine_check_files(bot_fire=True)), headers=AUTH)
            assert resp.status == 202, await resp.text()
            build_id = (await resp.json())["build_id"]
            assert json.loads((tmp_path / build_id / "request.json").read_text()).get("bot_fire") is True
            await finished(http, client, build_id)
            started = ENGINE_REQUESTS[build_id]
            assert started.bot_fire is True
            assert "bot_fire" in started.option_keys

    asyncio.run(go())
