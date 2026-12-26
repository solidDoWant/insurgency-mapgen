"""The engine check's ``measure_steps``: the sprint-throw and underbarrel runs, from the upload to the rows."""

from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path
from typing import Any

import pytest
from srctools.vpk import VPK
from temporalio.exceptions import ApplicationError
from temporalio.testing import ActivityEnvironment

from mapgen.build import engine_check as ec
from mapgen.build.gateway import UploadError, read_engine_check_upload
from mapgen.build.models import EngineCheckInput, EngineCheckResult
from mapgen.build.theater import Theater, load
from tests.build.test_engine_check_activity import BUILD, DONE, MAP, RUNS, STAMP, WEAPONS, _setup, _step
from tests.build.test_engine_check_damage import theater_text
from tests.build.test_gateway import AUTH, ENGINE_REQUESTS, engine_check_files, finished, gateway, make_tar

SOURCEMOD = Path(__file__).resolve().parents[2] / "images" / "builder" / "sourcemod"
WEAPON_TABLE = {"weapon_m4a1": "rifle", "weapon_m590": "shotgun"}
BOTH: dict[str, list[str]] = {
    "measure_steps": ["sprint_release_throw", "underbarrel_reload"],
    "measure_grenades": ["weapon_molotov", "weapon_m67"],
    "measure_weapons": ["weapon_m4a1", "weapon_akm"],
}
# The throwables that pass the name check, one more than a check takes.
NINE = [f"weapon_g{n}" for n in range(9)]


def _throw_line(grenade: str, planned: float, taken: int) -> str:
    thrown = "1.812" if taken else "-1"
    return (
        f"{STAMP} measure sprint_release_throw map={MAP} uid=2 weapon={grenade} planned={planned:.2f} "
        f"delay={planned:.3f} thrown={thrown} taken={taken} speed_press=203.6"
    )


def _underbarrel_line(rifle: str) -> str:
    return (
        f"{STAMP} measure underbarrel_reload map={MAP} uid=2 weapon={rifle} launcher=weapon_gp25_he "
        "upgrade=underbarrel_gp25_he press=0.500 start=0.516 loaded=1.656 refire=2.859 rifle_clip=29 "
        "rifle_clip_after=29"
    )


def _work() -> ec.ReloadPressWork:
    steps, grenades, weapons = (tuple(names) for names in BOTH.values())
    return ec.ReloadPressWork(steps, grenades, weapons)


# The grenades of the test theaters, each with whether it leaves a fire.
GRENADES = {"weapon_m67": False, "weapon_molotov": True}


def _theater(grenades: dict[str, bool]) -> Theater:
    """A theater with the two rifles of ``BOTH``, which are no grenades, and ``grenades``."""
    names = [*BOTH["measure_weapons"], *grenades]
    text = theater_text(dict.fromkeys(names, "ammo_a"), [], grenades=grenades)
    return load(lambda _name: text.encode("latin-1"), "t.theater")


def _added(work: ec.ReloadPressWork) -> dict[str, ec.EngineRun]:
    """The runs ``work`` adds to a plan, by name; every other run stays as it was."""
    plain = [run for lane in ec.plan(WEAPON_TABLE) for run in lane]
    runs = [run for lane in ec.plan(WEAPON_TABLE, reload_press=work) for run in lane]
    assert [run for run in runs if run in plain] == plain
    return {run.name: run for run in runs if run not in plain}


@pytest.mark.parametrize(
    "options",
    [
        {},
        BOTH,
        {"measure_steps": ["sprint_release_throw"], "measure_grenades": NINE[:8]},
        {"measure_steps": ["underbarrel_reload"], "measure_weapons": ["weapon_enfield"]},
    ],
)
def test_an_upload_names_the_measure_steps_with_their_grenades_and_weapons(options: dict[str, list[str]]) -> None:
    read, _, _ = read_engine_check_upload(make_tar(engine_check_files(**options)))
    for name in BOTH:
        assert getattr(read, name) == options.get(name, [])


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"measure_steps": ["jump"]}, "unknown measure step jump"),
        ({"measure_steps": ["sprint_release_throw"]}, "needs measure grenades"),
        ({"measure_steps": ["underbarrel_reload"]}, "needs measure weapons"),
        ({"measure_grenades": ["weapon_m67"]}, "need the measure step sprint_release_throw"),
        ({"measure_weapons": ["weapon_m4a1"]}, "need the measure step underbarrel_reload"),
        ({"measure_steps": ["sprint_release_throw"], "measure_grenades": NINE}, "at most 8 grenades"),
        ({"measure_steps": ["sprint_release_throw"], "measure_grenades": ["weapon_m67"] * 2}, "given twice"),
        ({"measure_steps": ["sprint_release_throw"], "measure_grenades": ['weapon_m67"; quit']}, "not a weapon"),
        ({"measure_steps": ["underbarrel_reload"], "measure_weapons": ["weapon_m249"]}, "no underbarrel launcher"),
    ],
)
def test_an_upload_with_measure_steps_that_cannot_run_is_refused(options: dict[str, Any], message: str) -> None:
    with pytest.raises(UploadError, match=message):
        read_engine_check_upload(make_tar(engine_check_files(**options)))


def test_each_grenade_gets_its_own_run_and_the_rifles_share_one() -> None:
    added = _added(_work())
    assert {name: dict(run.convars) for name, run in added.items()} == {
        "sprint-throw-1": {
            "mapgen_puppet_measure": "1",
            "mapgen_puppet_measure_steps": "sprint_release_throw",
            "mapgen_puppet_measure_grenades": "weapon_m67",
        },
        "sprint-throw-2": {
            "mapgen_puppet_measure": "1",
            "mapgen_puppet_measure_steps": "sprint_release_throw",
            "mapgen_puppet_measure_grenades": "weapon_molotov",
        },
        "underbarrel": {
            "mapgen_puppet_measure": "1",
            "mapgen_puppet_measure_steps": "underbarrel_reload",
            "mapgen_puppet_measure_weapons": "weapon_akm,weapon_m4a1",
        },
    }


def test_a_check_with_every_grenade_and_rifle_serves_the_files_of_each_run() -> None:
    work = ec.ReloadPressWork(ec.RELOAD_PRESS_STEPS, tuple(NINE[:8]), ec.UNDERBARREL_HOSTS)
    added = _added(work)
    assert len(added) == 9
    assert set(added) <= set(ec.RUN_NAMES)


def test_the_planned_time_of_the_added_runs_is_the_measured_time_of_their_steps() -> None:
    work = _work().check_theater(_theater(GRENADES))
    planned = {name: ec.planned_seconds([run], WEAPON_TABLE) - 8 for name, run in _added(work).items()}
    # Measured game seconds at timescale 4: a frag 456, a molotov 1052, and a rifle at most 44.
    assert planned == {"sprint-throw-1": 456 / 4, "sprint-throw-2": 1052 / 4, "underbarrel": 2 * 44 / 4}


@pytest.mark.parametrize(("name", "burns"), [("weapon_Molotov", True), ("weapon_new", True), ("weapon_f9", False)])
def test_the_theater_says_which_grenade_burns_whatever_its_name_and_case(name: str, burns: bool) -> None:
    work = ec.ReloadPressWork(("sprint_release_throw",), (name,))
    checked = work.check_theater(_theater({name.lower(): burns}))
    (run,) = _added(checked).values()
    assert ec.planned_seconds([run], WEAPON_TABLE) - 8 == (1052 if burns else 456) / 4


def test_a_weapon_that_is_no_grenade_in_the_theater_is_refused() -> None:
    work = ec.ReloadPressWork(("sprint_release_throw",), ("weapon_m67", "weapon_m4a1"))
    with pytest.raises(ec.EngineCheckError, match=r"^weapon_m4a1: not a grenade in the theater"):
        work.check_theater(_theater(GRENADES))


def test_the_plugin_does_the_underbarrel_step_for_the_rifles_a_check_accepts() -> None:
    source = (SOURCEMOD / "mapgen_magazine.inc").read_text()
    hosts = re.search(r"char UNDERBARREL_HOSTS\[\]\[\] = \{([^}]*)\};", source)
    assert hosts is not None
    assert sorted(re.findall(r'"([^"]+)"', hosts[1])) == sorted(ec.UNDERBARREL_HOSTS)
    limit = re.search(r"#define MEASURE_MAX_WEAPONS (\d+)", (SOURCEMOD / "mapgen_measure.inc").read_text())
    assert limit is not None
    assert int(limit[1]) == ec.MAX_SPRINT_THROWABLES


def _request(options: dict[str, list[str]]) -> EngineCheckInput:
    fields: dict[str, Any] = {"build_id": BUILD, "map_name": MAP, "weapons": WEAPONS, **options}
    return EngineCheckInput(**fields)


def _check(tmp_path: Path, runs: dict[str, Any], *, step_seconds: float = 30.0) -> tuple[EngineCheckResult, Path]:
    acts, folder = _setup(tmp_path, {**RUNS, **runs}, step_seconds=step_seconds)
    archive = VPK(tmp_path / "server" / "insurgency" / "insurgency_misc_dir.vpk", mode="w")
    names = [*WEAPONS, "weapon_akm", "weapon_m67", "weapon_molotov"]
    archive.add_file(
        "scripts/theaters/default_checkpoint.theater",
        theater_text(dict.fromkeys(names, "ammo_a"), [], grenades=GRENADES).encode("latin-1"),
    )
    archive.write_dirfile()
    request = _request(BOTH)
    result: EngineCheckResult = asyncio.run(ActivityEnvironment().run(acts.engine_check, request))
    return result, folder


def _played() -> dict[str, list[str]]:
    return {
        "sprint-throw-1": [
            _throw_line("weapon_m67", 0.1, 0),
            _throw_line("weapon_m67", 0.2, 1),
            _step("sprint_release_throw", "weapon_m67"),
            DONE,
        ],
        "sprint-throw-2": [
            _throw_line("weapon_molotov", 0.2, 1),
            _step("sprint_release_throw", "weapon_molotov"),
            DONE,
        ],
        # weapon_akm is not in the check's weapon table.
        "underbarrel": [_underbarrel_line("weapon_akm"), _step("underbarrel_reload", "weapon_akm"), DONE],
    }


def test_the_rows_of_the_measure_steps_are_written_to_measure_json(tmp_path: Path) -> None:
    result, folder = _check(tmp_path, _played())
    assert result.status == "ok", result.errors
    assert {"sprint-throw-1", "sprint-throw-2", "underbarrel"} <= {run.name for run in result.runs}
    measure = json.loads((folder / "measure.json").read_text())
    assert [(row["weapon"], row["planned"], row["taken"]) for row in measure["sprint_release_throw"]] == [
        ("weapon_m67", 0.1, 0),
        ("weapon_m67", 0.2, 1),
        ("weapon_molotov", 0.2, 1),
    ]
    assert [(row["weapon"], row["loaded"]) for row in measure["underbarrel_reload"]] == [("weapon_akm", 1.656)]


def test_a_sprint_throw_step_longer_than_the_step_limit_is_not_timed_out(tmp_path: Path) -> None:
    runs = _played()
    # Three waits of 0.8 s: the step is longer than the limit of 1.5 s, but no two tries are that far apart.
    slow = [line for planned in (0.1, 0.2, 0.3) for line in (_throw_line("weapon_molotov", planned, 1), "sleep:0.8")]
    runs["sprint-throw-2"] = [*slow, *runs["sprint-throw-2"][1:]]
    result, _ = _check(tmp_path, runs, step_seconds=1.5)
    assert result.status == "ok", result.errors


def test_a_grenade_that_the_theater_lacks_stops_the_check_before_any_run(tmp_path: Path) -> None:
    missing = {**BOTH, "measure_grenades": ["weapon_m67", "weapon_missing"]}
    acts, _ = _setup(tmp_path, dict(RUNS))
    archive = VPK(tmp_path / "server" / "insurgency" / "insurgency_misc_dir.vpk", mode="w")
    text = theater_text(dict.fromkeys([*WEAPONS, "weapon_m67"], "ammo_a"), [])
    archive.add_file("scripts/theaters/default_checkpoint.theater", text.encode("latin-1"))
    archive.write_dirfile()
    request = _request(missing)
    with pytest.raises(ApplicationError, match="weapon_missing, weapon_akm: not in the theater") as raised:
        asyncio.run(ActivityEnvironment().run(acts.engine_check, request))
    assert raised.value.non_retryable
    assert not (tmp_path / "seen.jsonl").exists()


def test_the_gateway_hands_the_measure_steps_to_the_check_and_stores_them(tmp_path: Path) -> None:
    async def go() -> None:
        async with gateway(tmp_path) as (http, client):
            resp = await http.post("/engine-checks", data=make_tar(engine_check_files(**BOTH)), headers=AUTH)
            assert resp.status == 202, await resp.text()
            build_id = (await resp.json())["build_id"]
            stored = json.loads((tmp_path / build_id / "request.json").read_text())
            assert {name: stored[name] for name in BOTH} == BOTH
            await finished(http, client, build_id)
            started = ENGINE_REQUESTS[build_id]
            assert {name: getattr(started, name) for name in BOTH} == BOTH
            assert set(BOTH) <= set(started.option_keys)

    asyncio.run(go())
