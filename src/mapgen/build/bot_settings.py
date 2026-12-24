"""The bot settings of the owner's servers, for an engine-check run that measures a stock bot.

The round server of an engine check runs the game's defaults. The owner's servers change how a stock bot aims, sees
and fires in ``cfg/betterbots.cfg``. ``BOT_SETTINGS`` holds each cvar of that file that can change the fire of a bot
that stands and sees one player, with the value of the settings file (`mapgen.sim.server_settings`). It leaves out the
cvars of grenades, rockets, movement, hearing and spawning. The owner's cfgs set no ``ins_bot_difficulty``; the entry
here is 1 (normal), the game's default, at which the exams play the stock bots.
"""

from __future__ import annotations

from collections.abc import Collection
from typing import Final

from mapgen.sim import server_settings

# Under the game folder of the round server; ``StockFireApplySettings`` (mapgen_stock_fire.inc) reads it.
BOT_SETTINGS_FILE = "addons/sourcemod/data/mapgen_bot_settings.txt"
_SERVER: Final = server_settings.load().with_plugin().settings
# The values of the owner's server with its plugin's layer, from the settings file (`mapgen.sim.server_settings`).
BOT_SETTINGS: tuple[tuple[str, str], ...] = (
    ("ins_bot_difficulty", _SERVER.get("ins_bot_difficulty", "1")),
    *((name, _SERVER[name]) for name in server_settings.BOT_CVARS),
)


def settings_text(without: Collection[str] = ()) -> str:
    """The settings file the plugin reads: one ``name value`` line for each cvar that is not in ``without``."""
    return "".join(f"{name} {value}\n" for name, value in BOT_SETTINGS if name not in without)
