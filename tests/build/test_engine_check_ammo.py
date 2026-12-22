"""The engine check's ``ammo`` option: the ammunition run, from the upload to the rows of measure.json."""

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
# The guns that the four ammunition steps measure, and the vest.
GUNS = [
    *("weapon_uzi", "weapon_m16a1", "weapon_rpk", "weapon_mp5", "weapon_scar", "weapon_m590", "weapon_m40a1"),
    *("weapon_toz", "weapon_m1014", "weapon_m4a1", "weapon_mk18", "weapon_sterling", "weapon_m249"),
]
VEST = "sec_chest_rig"


def _added() -> ec.EngineRun:
    plain = [run for lane in ec.plan(WEAPON_TABLE) for run in lane]
    runs = [run for lane in ec.plan(WEAPON_TABLE, ammo=True) for run in lane]
    assert [run for run in runs if run in plain] == plain
    (added,) = [run for run in runs if run not in plain]
    return added


def test_the_option_adds_one_run_of_the_four_steps_with_their_weapons_and_leaves_the_others() -> None:
    run = _added()
    assert run.name == "ammo"
    assert dict(run.convars) == {
        "mapgen_puppet_measure": "1",
        "mapgen_puppet_measure_steps": "ammo_dry,ammo_hold,ammo_spares,ammo_pickup",
        "mapgen_puppet_measure_ammo_dry": "weapon_uzi,weapon_m16a1,weapon_rpk,weapon_mp5,weapon_scar",
        "mapgen_puppet_measure_ammo_hold": "weapon_m590,weapon_m40a1",
        "mapgen_puppet_measure_ammo_spares": "weapon_m590,weapon_toz,weapon_m1014",
        "mapgen_puppet_measure_ammo_vest": "sec_chest_rig",
        "mapgen_puppet_measure_ammo_pickup": (
            "weapon_m4a1=weapon_mk18,weapon_mp5=weapon_sterling,weapon_m4a1=weapon_m249"
        ),
    }
    # The dropped guns come from a teammate that dies.
    assert run.puppets == 2
    assert run.bots == 0
    assert run.name in ec.RUN_NAMES


def test_the_plugin_has_every_setting_of_the_run() -> None:
    source = "".join(path.read_text() for path in SOURCEMOD.glob("*.inc"))
    created = set(re.findall(r'CreateConVar\("(\w+)"', source))
    assert {name for name, _ in _added().convars} - {"mapgen_puppet_measure"} <= created


def test_the_run_goes_on_the_lane_with_the_least_planned_time() -> None:
    plain = [ec.planned_seconds(lane, WEAPON_TABLE) for lane in ec.plan(WEAPON_TABLE)]
    lanes = ec.plan(WEAPON_TABLE, ammo=True)
    (chosen,) = [n for n, lane in enumerate(lanes) if any(run.name == "ammo" for run in lane)]
    assert plain[chosen] == min(plain)
    assert ec.planned_seconds(lanes[chosen], WEAPON_TABLE) > plain[chosen]


def _theater(tmp_path: Path, guns: list[str], gear: list[str]) -> None:
    archive = VPK(tmp_path / "server" / "insurgency" / "insurgency_misc_dir.vpk", mode="w")
    text = theater_text(dict.fromkeys([*WEAPONS, *guns], "ammo_a"), gear)
    archive.add_file("scripts/theaters/default_checkpoint.theater", text.encode("latin-1"))
    archive.write_dirfile()


def _request() -> EngineCheckInput:
    return EngineCheckInput(build_id=BUILD, map_name=MAP, weapons=WEAPONS, ammo=True)


def _played() -> list[str]:
    dry = f"{STAMP} measure ammo_dry map={MAP} uid=2 weapon=weapon_uzi magazine=30 clip_start=29 chambered_start=1"
    reload = f"{STAMP} measure ammo_reload map={MAP} uid=2 weapon=weapon_uzi clip_before=0 chambered_before=0"
    spares = f"{STAMP} measure ammo_spares map={MAP} uid=2 weapon=weapon_toz vest={VEST} worn=1 magazine=6"
    return [
        f"{dry} shots=30 clip_end=0 chambered_end=0",
        f"{reload} seconds=3.140 ready=3.200 clip_after=29 chambered_after=1",
        _step("ammo_dry", "weapon_uzi"),
        _step("ammo_hold", "weapon_m590"),
        f"{spares} clip_given=6 chambered_given=0 reserve_given=18 clip=5 chambered=1 reserve=18",
        _step("ammo_spares", "weapon_toz"),
        _step("ammo_pickup", "weapon_m4a1"),
        DONE,
    ]


def test_the_rows_of_the_ammunition_run_are_written_to_measure_json(tmp_path: Path) -> None:
    acts, folder = _setup(tmp_path, {**RUNS, "ammo": _played()})
    _theater(tmp_path, GUNS, [VEST])
    result: EngineCheckResult = asyncio.run(ActivityEnvironment().run(acts.engine_check, _request()))
    assert result.status == "ok", result.errors
    assert "ammo" in {run.name for run in result.runs}
    measure = json.loads((folder / "measure.json").read_text())
    assert [(row["weapon"], row["shots"]["values"]) for row in measure["ammo_dry"]] == [("weapon_uzi", [30])]
    assert [row["seconds"]["median"] for row in measure["ammo_reload"]] == [3.14]
    assert [(row["vest"], row["reserve"]["median"]) for row in measure["ammo_spares"]] == [(VEST, 18)]


@pytest.mark.parametrize("missing", [*GUNS, VEST])
def test_a_theater_without_a_gun_or_the_vest_of_the_run_stops_the_check_before_any_run(
    tmp_path: Path, missing: str
) -> None:
    acts, _ = _setup(tmp_path, dict(RUNS))
    table = {name: kind for name, kind in WEAPONS.items() if name != missing}
    archive = VPK(tmp_path / "server" / "insurgency" / "insurgency_misc_dir.vpk", mode="w")
    text = theater_text(
        dict.fromkeys([name for name in [*table, *GUNS] if name != missing], "ammo_a"),
        [] if missing == VEST else [VEST],
    )
    archive.add_file("scripts/theaters/default_checkpoint.theater", text.encode("latin-1"))
    archive.write_dirfile()
    request = EngineCheckInput(build_id=BUILD, map_name=MAP, weapons=table, ammo=True)
    with pytest.raises(ApplicationError, match=f"needs {missing}: not in the theater") as raised:
        asyncio.run(ActivityEnvironment().run(acts.engine_check, request))
    assert raised.value.non_retryable
    assert not (tmp_path / "seen.jsonl").exists()


def test_a_server_without_a_theater_stops_the_check_before_any_run(tmp_path: Path) -> None:
    acts, _ = _setup(tmp_path, dict(RUNS))
    with pytest.raises(ApplicationError, match="the ammunition run needs the server's theater") as raised:
        asyncio.run(ActivityEnvironment().run(acts.engine_check, _request()))
    assert raised.value.non_retryable
    assert not (tmp_path / "seen.jsonl").exists()


@pytest.mark.parametrize("asked", [True, False])
def test_an_upload_asks_for_the_ammunition_run_with_one_option(asked: bool) -> None:
    options = {"ammo": True} if asked else {}
    read, _, _ = read_engine_check_upload(make_tar(engine_check_files(**options)))
    assert read.ammo is asked


def test_the_gateway_hands_the_option_to_the_check_and_stores_it(tmp_path: Path) -> None:
    async def go() -> None:
        async with gateway(tmp_path) as (http, client):
            resp = await http.post("/engine-checks", data=make_tar(engine_check_files(ammo=True)), headers=AUTH)
            assert resp.status == 202, await resp.text()
            build_id = (await resp.json())["build_id"]
            assert json.loads((tmp_path / build_id / "request.json").read_text())["ammo"] is True
            await finished(http, client, build_id)
            started = ENGINE_REQUESTS[build_id]
            assert started.ammo is True
            assert "ammo" in started.option_keys

    asyncio.run(go())
