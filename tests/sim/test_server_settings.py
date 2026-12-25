"""The settings file of the owner's server: what the command takes from the cfgs, what it names, and who reads it."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from mapgen.sim import server_settings as ss
from mapgen.sim.settings import OWNER_SERVER, SETTING_RANGES

SECRET = "not-a-gameplay-value"
THEATER = """"theater"
{
    "player_settings"
    {
        "speed"
        {
            "speed_run" "170"
        }
    }
}
"""


def _server(tmp_path: Path, checkpoint: str = "mp_cp_capture_time 45\nins_bot_rpg_minimum_player_cluster 1\n") -> Path:
    cfg = tmp_path / "server" / "cfg"
    (cfg / "sourcemod").mkdir(parents=True, exist_ok=True)
    (cfg / "server.cfg").write_text(
        f'rcon_password "{SECRET}"\nhostname "{SECRET}"\nsv_new_rule "{SECRET}"\nmp_theater_override "toy"\n'
    )
    (cfg / "server_checkpoint.cfg").write_text(checkpoint)
    (cfg / "sourcemod" / "plugin.respawn.cfg").write_text('sm_respawn_enabled "1"\n')
    (cfg / "betterbots.cfg").write_text(
        'sm_cvar ins_bot_rpg_minimum_player_cluster 5 // rockets\nbot_attackdelay_base ".75"\n'
    )
    (tmp_path / "toy_checkpoint.theater").write_text(THEATER)
    return tmp_path / "server"


def test_only_gameplay_values_reach_the_file_and_the_other_settings_are_named(tmp_path: Path) -> None:
    document = ss.build(_server(tmp_path), tmp_path)
    assert SECRET not in json.dumps(document)
    # server_checkpoint.cfg beats betterbots.cfg, as the cvars of the server's real rounds show.
    assert document["settings"]["ins_bot_rpg_minimum_player_cluster"] == "1"
    assert document["conflicts"]["ins_bot_rpg_minimum_player_cluster"]
    # What only the respawn plugin runs is a layer of its own, not a part of the settings.
    assert "bot_attackdelay_base" not in document["settings"]
    assert "sm_respawn_enabled" not in document["settings"]
    assert document["plugins"] == {ss.PLUGIN: {"bot_attackdelay_base": "0.75", "sm_respawn_enabled": "1"}}
    assert document["unknown"] == ["sv_new_rule"]
    assert {"hostname"} <= set(document["administration"])
    assert "rcon_password" in document["administration"]
    assert document["unreadable_lines"] == 0
    assert document["theater"] == {"name": "toy", "player": {"speed/speed_run": 170}}


def test_check_names_each_difference_and_a_hand_edit_is_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    server, out = _server(tmp_path), tmp_path / "settings.json"
    args = [str(server), str(tmp_path), "--out", str(out)]
    assert ss.main(args) == 0
    assert ss.main([*args, "--check"]) == 0
    _server(tmp_path, checkpoint="mp_cp_capture_time 20\nmp_roundtime 600\n")
    capsys.readouterr()
    assert ss.main([*args, "--check"]) == 1
    printed = capsys.readouterr().out
    assert "setting mp_cp_capture_time: file 45, server 20" in printed
    assert "setting mp_roundtime: file not set, server 600" in printed
    assert SECRET not in printed
    document = json.loads(out.read_text())
    switches = {"counterattack_disable": False, "counterattack_always": False, "supply_gain": True}
    switches["friendly_fire_explosives"] = False
    assert ss.read(out).game_fields() == {"capture_time": 45.0, **switches}
    document["settings"]["mp_cp_capture_time"] = "46"
    out.write_text(json.dumps(document))
    with pytest.raises(ss.ServerSettingsError, match="hash"):
        ss.read(out)


def test_the_plugins_settings_are_off_until_they_are_asked_for(tmp_path: Path) -> None:
    out = tmp_path / "settings.json"
    assert ss.main([str(_server(tmp_path)), str(tmp_path), "--out", str(out)]) == 0
    read = ss.read(out)
    assert read.number("bot_attackdelay_base", 1.0) == 1.0
    assert read.with_plugin().number("bot_attackdelay_base", 1.0) == 0.75
    assert read.with_plugin().number("ins_bot_rpg_minimum_player_cluster", 2.0) == 1.0


def test_the_owner_profile_and_the_ranges_come_from_the_committed_file() -> None:
    server = ss.load()
    assert OWNER_SERVER.capture_time == server.number("mp_cp_capture_time", -1.0)
    assert OWNER_SERVER.round_time == server.number("mp_roundtime", -1.0)
    # The game's own rules: its counterattacks, and nothing that the server's plugins do.
    assert not OWNER_SERVER.counterattack_disable
    assert OWNER_SERVER.counterattack_chance is None
    assert not OWNER_SERVER.bm2_respawn
    assert OWNER_SERVER.respawn_mode == "game"
    for name, r in SETTING_RANGES.items():
        assert r.centre == getattr(OWNER_SERVER, name)
    document = json.loads(ss.FILE.read_text())
    for layer in (document["settings"], *document["plugins"].values()):
        assert set(layer) <= ss.PLAYED | ss.NOT_PLAYED
    # A stock bot of the default profile has the game's own aim, sight and fire.
    # (The playlist's `bot_damage` reaches the settings, and the game uses it in single player only.)
    assert {n for n in document["settings"] if n.startswith("bot_")} <= {"bot_damage"}
    assert server.with_plugin().number("bot_recoil_multiplier", 0.8) != server.number("bot_recoil_multiplier", 0.8)
    assert not ss.PLAYED & ss.NOT_PLAYED


def test_an_edited_theater_reaches_the_stamina_and_the_suppression_without_a_change_of_code(tmp_path: Path) -> None:
    document = json.loads(ss.FILE.read_text())
    player = document["theater"]["player"]
    player["stamina/stamina_sprint_take"] = 5.0
    player["suppression/suppression_resistance"] = 0.5
    document["hash"] = ss._digest(document)
    other = tmp_path / "settings.json"
    other.write_text(json.dumps(document))
    script = (
        "from mapgen.sim import jaxsuppression, stamina;"
        "print(stamina.SPRINT_TAKE, jaxsuppression.Suppression(()).resistance)"
    )
    run = subprocess.run(
        [sys.executable, "-c", script],
        env={**os.environ, ss.ENV: str(other)},
        capture_output=True,
        text=True,
        check=True,
    )
    assert run.stdout.split() == ["5.0", "0.5"]
