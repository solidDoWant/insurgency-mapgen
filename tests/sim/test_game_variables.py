"""The game's variables that the simulator has a rule for: each is read from the server's settings, or is named here as
still a fixed number. A new name in the list has to be one of the two."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

from mapgen.sim import server_settings
from mapgen.sim.jaxstock import STOCK_CVARS, STOCK_SETTINGS, _owners

VARIABLES = json.loads((Path(__file__).parents[1] / "fixtures" / "game_variables.json").read_text())
_SENSES = (
    "dark_near",
    "light_low",
    "light_medium",
    "turn_fight",
    "turn_idle",
    "look_ahead",
    "newthreat",
    "falloff_suppressed",
    "falloff_combat",
    "falloff_default",
)


def test_each_variable_is_read_from_the_settings_or_named_as_a_fixed_number() -> None:
    both = sorted(n for n, v in VARIABLES.items() if "fixed" in v and n.lower() in server_settings.PLAYED)
    neither = sorted(n for n, v in VARIABLES.items() if "fixed" not in v and n.lower() not in server_settings.PLAYED)
    assert (both, neither) == ([], [])


def test_a_read_variable_of_the_stock_bots_starts_at_the_games_default() -> None:
    defaults = {STOCK_CVARS[n]: pair[0] for n, pair in STOCK_SETTINGS.items() if n != "share_unseen"}
    assert {n: defaults[n] for n in VARIABLES if n in defaults} == {
        n: v["default"] for n, v in VARIABLES.items() if n in defaults
    }


def test_a_servers_value_of_each_of_these_variables_reaches_the_stock_bots() -> None:
    server = server_settings.load()
    changed = replace(server, settings={**server.settings, **{STOCK_CVARS[n]: "3" for n in _SENSES}})
    assert {n: _owners(n, changed) for n in _SENSES} == dict.fromkeys(_SENSES, 3.0)
