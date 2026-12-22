"""The engine check's combat rule steps: the runs of hit_slow, spawn_protection and bot_damage, from the upload
to the rows."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest
from srctools.vpk import VPK
from temporalio.exceptions import ApplicationError
from temporalio.testing import ActivityEnvironment

from mapgen.build import engine_check as ec
from mapgen.build.gateway import UploadError, read_engine_check_upload
from mapgen.build.models import EngineCheckInput, EngineCheckResult
from tests.build.test_engine_check_activity import BUILD, DONE, MAP, RUNS, WEAPONS, _setup, _step
from tests.build.test_engine_check_damage import theater_text
from tests.build.test_gateway import AUTH, ENGINE_REQUESTS, engine_check_files, finished, gateway, make_tar
from tests.build.test_measure_combat import SLOWED, hit_line, shot_line, slow_lines, try_line, victim_line

WEAPON_TABLE = {"weapon_m4a1": "rifle", "weapon_m590": "shotgun"}
STEPS = ["hit_slow", "spawn_protection", "bot_damage"]
ALL: dict[str, Any] = {"measure_steps": STEPS, "measure_armour": "heavy_armor"}


def _added(work: ec.CombatRuleWork) -> dict[str, ec.EngineRun]:
    """The runs ``work`` adds to a plan, by name; every other run stays as it was."""
    plain = [run for lane in ec.plan(WEAPON_TABLE) for run in lane]
    runs = [run for lane in ec.plan(WEAPON_TABLE, combat=work) for run in lane]
    assert [run for run in runs if run in plain] == plain
    return {run.name: run for run in runs if run not in plain}


def test_each_combat_step_has_its_own_run_with_its_players() -> None:
    added = _added(ec.CombatRuleWork(tuple(STEPS), "heavy_armor"))
    assert {name: (run.puppets, run.insurgents, run.bots) for name, run in added.items()} == {
        "hit-slow": (1, 1, 0),
        "spawn-protection": (2, 1, 0),
        "bot-damage": (1, 0, 1),
    }
    settings = {name: dict(run.convars) for name, run in added.items()}
    assert settings == {
        "hit-slow": {
            "mapgen_puppet_measure": "1",
            "mapgen_puppet_measure_steps": "hit_slow",
            "mapgen_puppet_measure_hit_slow": "weapon_m4a1",
            "mapgen_puppet_measure_hit_slow_armour": "heavy_armor",
        },
        "spawn-protection": {
            "mapgen_puppet_measure": "1",
            "mapgen_puppet_measure_steps": "spawn_protection",
            "mapgen_puppet_measure_spawn_protection": "weapon_m4a1",
        },
        "bot-damage": {
            "mapgen_puppet_measure": "1",
            "mapgen_puppet_measure_steps": "bot_damage",
            "mapgen_puppet_measure_bot_damage": "1,0.25,0",
        },
    }
    assert set(added) <= set(ec.RUN_NAMES)


def test_a_check_plays_only_the_combat_steps_it_asks_for() -> None:
    assert list(_added(ec.CombatRuleWork(("bot_damage",)))) == ["bot-damage"]


def test_the_combat_steps_go_with_the_other_measure_steps() -> None:
    options = {
        "measure_steps": ["underbarrel_reload", *STEPS],
        "measure_weapons": ["weapon_m4a1"],
        "measure_armour": "heavy_armor",
    }
    read, _, _ = read_engine_check_upload(make_tar(engine_check_files(**options)))
    press, combat = ec.measure_step_work(
        read.measure_steps, read.measure_grenades, read.measure_weapons, read.measure_armour
    )
    assert [run.name for run in [*press.runs(), *combat.runs()]] == [
        "underbarrel",
        "hit-slow",
        "spawn-protection",
        "bot-damage",
    ]


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"measure_steps": ["hit_slow"]}, "hit_slow needs measure armour"),
        ({"measure_armour": "heavy_armor"}, "needs the measure step hit_slow"),
        ({"measure_steps": ["bot_damage"], "measure_armour": "heavy_armor"}, "needs the measure step hit_slow"),
        ({"measure_steps": ["bot_damage", "bot_damage"]}, "given twice"),
        ({"measure_steps": ["hit_slow"], "measure_armour": 'x"; quit'}, "must be 1 to 64 letters"),
        ({"measure_steps": ["bot_damage", "jump"]}, "unknown measure step jump"),
    ],
)
def test_an_upload_with_combat_steps_that_cannot_run_is_refused(options: dict[str, Any], message: str) -> None:
    with pytest.raises(UploadError, match=message):
        read_engine_check_upload(make_tar(engine_check_files(**options)))


def _check(
    tmp_path: Path, runs: dict[str, Any], *, step_seconds: float = 30.0, armour: str = "heavy_armor"
) -> tuple[EngineCheckResult, Path]:
    acts, folder = _setup(tmp_path, {**RUNS, **runs}, step_seconds=step_seconds)
    archive = VPK(tmp_path / "server" / "insurgency" / "insurgency_misc_dir.vpk", mode="w")
    text = theater_text(dict.fromkeys([*WEAPONS, "weapon_m67"], "ammo_a"), ["heavy_armor"])
    archive.add_file("scripts/theaters/default_checkpoint.theater", text.encode("latin-1"))
    archive.write_dirfile()
    request = EngineCheckInput(
        build_id=BUILD, map_name=MAP, weapons=WEAPONS, measure_steps=STEPS, measure_armour=armour
    )
    result: EngineCheckResult = asyncio.run(ActivityEnvironment().run(acts.engine_check, request))
    return result, folder


def _played() -> dict[str, list[str]]:
    return {
        "hit-slow": [*slow_lines("chest", SLOWED), _step("hit_slow", "weapon_m4a1"), DONE],
        "spawn-protection": [
            shot_line("early"),
            shot_line("late", planned=31.0, lost=80),
            _step("spawn_protection", "weapon_m4a1"),
            DONE,
        ],
        "bot-damage": [
            victim_line(0, 0),
            hit_line(1.0, 40),
            try_line(1.0, 1, 1),
            _step("bot_damage", "none"),
            DONE,
        ],
    }


def test_the_three_tables_of_a_check_are_in_measure_json(tmp_path: Path) -> None:
    result, folder = _check(tmp_path, _played())
    assert result.status == "ok", result.errors
    measure = json.loads((folder / "measure.json").read_text())
    assert [(row["case"], row["lowest"], row["modifier_back"]) for row in measure["hit_slow"]] == [("chest", 0.6, 1.0)]
    assert [(row["case"], row["hurt"]) for row in measure["spawn_protection"]] == [("early", "no"), ("late", "yes")]
    assert [(row["value"], row["lost"]) for row in measure["bot_damage"]] == [(1.0, 40.0)]
    assert measure["bot_damage_victim"]["is_bot"] == "no"
    seen = {row["run"]: row for row in map(json.loads, (tmp_path / "seen.jsonl").read_text().splitlines())}
    players = {
        name: ("mapgen_puppet_count 2\n" in seen[name]["cfg"], "mapgen_puppet_insurgent_count 1\n" in seen[name]["cfg"])
        for name in ("hit-slow", "spawn-protection", "bot-damage")
    }
    assert players == {"hit-slow": (False, True), "spawn-protection": (True, True), "bot-damage": (False, False)}
    # Only the run with a stock bot plays with the nav mesh.
    assert {name for name in players if seen[name]["nav"]} == {"bot-damage"}


@pytest.mark.parametrize("name", ["hit-slow", "spawn-protection", "bot-damage"])
def test_a_combat_step_longer_than_the_step_limit_is_not_timed_out(tmp_path: Path, name: str) -> None:
    tries = {
        "hit-slow": [slow_lines("chest", SLOWED, number=number) for number in range(3)],
        "spawn-protection": [[shot_line("early")]] * 3,
        "bot-damage": [[hit_line(1.0, 40)]] * 3,
    }[name]
    runs = _played()
    # Three waits of 0.8 s: the step is longer than the limit of 1.5 s, but no two tries are that far apart.
    runs[name] = [*(line for lines in tries for line in [*lines, "sleep:0.8"]), *runs[name]]
    result, _ = _check(tmp_path, runs, step_seconds=1.5)
    assert result.status == "ok", result.errors


def test_a_combat_run_that_plays_no_step_fails_the_check(tmp_path: Path) -> None:
    result, _ = _check(tmp_path, {**_played(), "spawn-protection": [DONE]})
    assert any("spawn-protection: planned steps wrote no step line: spawn_protection" in e for e in result.errors)


def test_an_armour_item_that_the_theater_lacks_stops_the_check_before_any_run(tmp_path: Path) -> None:
    with pytest.raises(ApplicationError, match="missing_armor: not in the theater") as raised:
        _check(tmp_path, _played(), armour="missing_armor")
    assert raised.value.non_retryable
    assert not (tmp_path / "seen.jsonl").exists()


@pytest.mark.parametrize(
    ("steps", "weapons", "missing"),
    [
        (("hit_slow",), ["weapon_m67"], "weapon_m4a1"),
        (("spawn_protection",), ["weapon_m4a1"], "weapon_m67"),
        (("bot_damage",), [], None),
    ],
)
def test_a_step_needs_only_its_own_weapons_in_the_theater(
    steps: tuple[str, ...], weapons: list[str], missing: str | None
) -> None:
    work = ec.CombatRuleWork(steps, "heavy_armor" if "hit_slow" in steps else None)
    if missing is None:
        work.check_theater(weapons, [])
        return
    with pytest.raises(ec.EngineCheckError, match=f"^{missing}: not in the theater"):
        work.check_theater(weapons, ["heavy_armor"])


def test_the_gateway_hands_the_combat_steps_to_the_check_and_stores_them(tmp_path: Path) -> None:
    async def go() -> None:
        async with gateway(tmp_path) as (http, client):
            resp = await http.post("/engine-checks", data=make_tar(engine_check_files(**ALL)), headers=AUTH)
            assert resp.status == 202, await resp.text()
            build_id = (await resp.json())["build_id"]
            stored = json.loads((tmp_path / build_id / "request.json").read_text())
            assert {name: stored[name] for name in ALL} == ALL
            await finished(http, client, build_id)
            started = ENGINE_REQUESTS[build_id]
            assert {name: getattr(started, name) for name in ALL} == ALL
            assert set(ALL) <= set(started.option_keys)

    asyncio.run(go())
