"""The puppet plugin racks each firearm after a spawn or a resupply, and the build option that turns it off."""

from __future__ import annotations

import asyncio
import json
import re
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from temporalio.exceptions import ApplicationError

from mapgen import cli
from mapgen.build import activities as act
from mapgen.build import playtest as pt
from mapgen.build import submit
from mapgen.build.gateway import read_baseline_request, read_upload
from mapgen.build.models import PlaytestInput
from mapgen.build.puppet_rack import Rack, read_racks
from mapgen.build.remote import TOKEN_ENV, URL_ENV, RemoteBuildError
from tests.build.puppet_source import SOURCEMOD, puppet_source
from tests.build.test_build_activities import (
    BUILD,
    KILL,
    MAP,
    bot_lines,
    play,
    run,
    server_setup,
    stock_request,
    stock_setup,
)
from tests.build.test_gateway import AUTH, TOKEN, baseline_body, finished, gateway, good_files, make_tar
from tests.sim.test_scripted import two_route_map

STAMP = "L 01/02/2030 - 10:00:00: "


def _function_body(source: str, signature: str) -> str:
    start = source.index(signature)
    return source[start : source.index("\n}\n", start)]


def _rack_format() -> str:
    match = re.search(r'LogToGame\("(mapgen_puppet rack [^"]*)"', puppet_source())
    assert match is not None, "the plugin logs no rack line"
    return match[1]


def test_the_plugin_rack_line_is_the_line_the_reader_reads() -> None:
    line = STAMP + _rack_format() % (8, "weapon_m4a1", 12.5)
    assert read_racks([line]) == [Rack(uid=8, weapon="weapon_m4a1", t=12.5)]


def test_the_rack_line_is_logged_once_a_drawn_firearm_can_fire_and_never_presses_fire() -> None:
    step = _function_body(puppet_source(), "bool RackStep(int client)")
    ready = step.index("MeasureRackReady(client, weapon)")
    assert ready < step.index('LogToGame("mapgen_puppet rack ')
    assert "MeasureSwitch(client, weapon);" in step
    assert "INS_ATTACK1" not in step
    # The list holds firearms only: weapons with a magazine.
    assert "MeasureMaxClip(weapon) > 0" in _function_body(puppet_source(), "int ListRackWeapons(int client)")


def test_a_racking_puppet_stands_still_and_holds_fire() -> None:
    run = _function_body(puppet_source(), "public Action OnPlayerRunCmd(")
    rack = run.index("if (RackStep(client))")
    held = run[rack : run.index("}", rack)]
    for line in ("dx = 0.0;", "dy = 0.0;", "fire = false;"):
        assert line in held
    assert rack < run.index("CheckLineOfFire(client, eye, view, fire, dx, dy, scale);")


def test_a_spawn_and_a_resupply_start_a_rack_and_a_death_stops_it() -> None:
    source = puppet_source()
    spawn = _function_body(source, "public void Event_PlayerSpawn(")
    assert "ArmRack(client);" in spawn
    assert 'AddCommandListener(Command_Resupply, "inventory_resupply");' in source
    assert "RackCreateConVars();" in _function_body(source, "public void OnPluginStart()")
    assert "ArmRack(client);" in _function_body(source, "public Action Command_Resupply(")
    assert "DisarmRack(victim);" in _function_body(source, "public void Event_PlayerDeath(")


def test_the_rack_is_on_by_default_and_never_runs_while_the_puppet_measures() -> None:
    source = puppet_source()
    assert 'CreateConVar("mapgen_puppet_rack", "1",' in source
    arm = _function_body(source, "void ArmRack(int client)")
    assert "!g_puppetRack.BoolValue" in arm
    assert "Measuring()" in arm


@pytest.mark.parametrize(("rack", "value"), [(True, 1), (False, 0)])
def test_the_puppet_config_carries_the_rack_option(tmp_path: Path, rack: bool, value: int) -> None:
    pt.write_puppet_config(tmp_path, 3, "http://x", rack=rack)
    assert f"mapgen_puppet_rack {value}\n" in (tmp_path / pt.GAME / pt.PUPPET_CONFIG).read_text()


def test_the_puppet_config_racks_by_default(tmp_path: Path) -> None:
    pt.write_puppet_config(tmp_path, 3, "http://x")
    assert "mapgen_puppet_rack 1\n" in (tmp_path / pt.GAME / pt.PUPPET_CONFIG).read_text()


def test_the_plugin_moves_a_puppet_by_itself_only_with_the_setting_that_is_off_by_default(tmp_path: Path) -> None:
    source = puppet_source()
    assert 'CreateConVar("mapgen_puppet_movement_helpers", "0",' in source
    check = _function_body(source, "void CheckLineOfFire(")
    assert check.count("Sidestep(") == 1
    assert check.index("if (g_movementHelpers.BoolValue)") < check.index("Sidestep(")
    run = _function_body(source, "public Action OnPlayerRunCmd(")
    assert run.count("GuardStuck(") == 1
    assert run.index("if (g_movementHelpers.BoolValue)") < run.index("GuardStuck(")
    config = tmp_path / pt.GAME / pt.PUPPET_CONFIG
    pt.write_puppet_config(tmp_path, 3, "http://x")
    assert "mapgen_puppet_movement_helpers 0\n" in config.read_text()
    pt.write_puppet_config(tmp_path, 3, "http://x", movement_helpers=True)
    assert "mapgen_puppet_movement_helpers 1\n" in config.read_text()


def test_the_puppet_rack_option_defaults_to_on_and_accepts_off() -> None:
    assert read_upload(make_tar(good_files()))[0].puppet_rack is True
    assert read_baseline_request(baseline_body(map="ministry")).puppet_rack is True
    assert read_upload(make_tar(good_files(puppet_rack=False)))[0].puppet_rack is False
    assert read_baseline_request(baseline_body(map="ministry", puppet_rack=False)).puppet_rack is False


def test_remote_build_sends_puppet_rack_only_when_turned_off(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sent: dict[str, Any] = {}

    def capture(name: str, vmf: bytes, script: bytes, options: dict[str, Any]) -> bytes:
        sent.update(options)
        raise RemoteBuildError("stop after packing")

    monkeypatch.setenv(URL_ENV, "http://x")
    monkeypatch.setenv(TOKEN_ENV, TOKEN)
    monkeypatch.setattr(submit, "pack_request", capture)
    args = ["remote-build", "specs/examples/first.yaml", "--out", str(tmp_path / "out"), "--puppets", "4"]
    assert cli.main([*args, "--no-puppet-rack"]) == 1
    assert sent["puppet_rack"] is False
    sent.clear()
    assert cli.main(args) == 1
    assert "puppet_rack" not in sent


def test_the_request_record_keeps_puppet_rack_only_when_it_is_off(tmp_path: Path) -> None:
    async def go() -> None:
        async with gateway(tmp_path) as (http, client):
            for fields in ({}, {"puppet_rack": False}, {"puppet_charges": False}):
                resp = await http.post("/baselines", data=baseline_body(map="ministry", **fields), headers=AUTH)
                assert resp.status == 202, await resp.text()
                build_id = (await resp.json())["build_id"]
                await finished(http, client, build_id)
                stored = json.loads((tmp_path / build_id / "request.json").read_text())
                assert stored.get("puppet_rack") == fields.get("puppet_rack")
                assert stored.get("puppet_charges") == fields.get("puppet_charges")

    asyncio.run(go())


@pytest.mark.parametrize(("rack", "value"), [(True, 1), (False, 0)])
def test_a_puppet_round_writes_the_rack_option_into_the_puppet_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, rack: bool, value: int
) -> None:
    # Any free port: the fixed brain port may be taken by a puppet round of a parallel test.
    monkeypatch.setattr(act, "brain_port", lambda number: 0)
    acts, folder = server_setup(tmp_path, {"round": [*bot_lines(0, 4), KILL]})

    async def sim_map(request: PlaytestInput, root: Path) -> Any:
        return two_route_map()

    acts._puppet_sim_map = sim_map
    req = PlaytestInput(
        build_id=BUILD, map_name=MAP, rounds=1, round_minutes=1, bots_per_team=6, puppets=6, puppet_rack=rack
    )

    result = play(acts, folder, req)

    assert result.status == "ok", result.errors
    config = (tmp_path / "server" / pt.GAME / pt.PUPPET_CONFIG).read_text()
    assert f"mapgen_puppet_rack {value}\n" in config
    # The build worker's brain is scripted.
    assert "mapgen_puppet_movement_helpers 1\n" in config


def test_the_stand_in_charge_is_on_by_default_and_a_request_can_turn_it_off() -> None:
    assert read_upload(make_tar(good_files()))[0].puppet_charges is True
    assert read_baseline_request(baseline_body(map="ministry")).puppet_charges is True
    assert read_upload(make_tar(good_files(puppet_charges=False)))[0].puppet_charges is False
    assert read_baseline_request(baseline_body(map="ministry", puppet_charges=False)).puppet_charges is False


def test_remote_build_sends_puppet_charges_only_when_turned_off(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sent: dict[str, Any] = {}

    def capture(name: str, vmf: bytes, script: bytes, options: dict[str, Any]) -> bytes:
        sent.update(options)
        raise RemoteBuildError("stop after packing")

    monkeypatch.setenv(URL_ENV, "http://x")
    monkeypatch.setenv(TOKEN_ENV, TOKEN)
    monkeypatch.setattr(submit, "pack_request", capture)
    args = ["remote-build", "specs/examples/first.yaml", "--out", str(tmp_path / "out"), "--puppets", "4"]
    assert cli.main([*args, "--no-puppet-charges"]) == 1
    assert sent["puppet_charges"] is False
    sent.clear()
    assert cli.main(args) == 1
    assert "puppet_charges" not in sent


@pytest.mark.parametrize("charges", [True, False])
def test_a_puppet_round_asks_for_the_stand_in_charge_as_the_request_says(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, charges: bool
) -> None:
    asked: list[bool] = []

    def capture(*args: Any, **kwargs: Any) -> bool:
        asked.append(kwargs["puppet_charges"])
        # Nothing after the install matters here.
        raise OSError("stop")

    monkeypatch.setattr(pt, "install_sourcemod", capture)
    acts, _ = stock_setup(tmp_path)

    with pytest.raises(ApplicationError):
        run(acts.baseline, replace(stock_request(), puppets=6, puppet_charges=charges))

    assert asked == [charges]


def test_the_plugin_logs_the_explosives_a_puppet_carries_at_each_change() -> None:
    throw = (SOURCEMOD / "mapgen_throw.inc").read_text()
    log = _function_body((SOURCEMOD / "mapgen_orders.inc").read_text(), "void CarriedLog(int client)")
    assert "mapgen_puppet carries uid=%d t=%.2f items=%s" in log
    assert log.index("!StrEqual(items, g_carried[client])") < log.index("LogToGame(")
    assert "CarriedLog(client);" in _function_body(throw, "void ThrowAddBody(JSONObject body, int client)")
    assert 'g_carried[client] = "";' in _function_body(throw, "void ThrowSpawn(int client)")
