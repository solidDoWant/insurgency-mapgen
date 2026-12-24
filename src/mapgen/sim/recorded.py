"""The settings a recorded server ran with, for a comparison of the simulator with that recording.

A recording holds the cvars of its server (``settings.cvars``). A comparison plays those and nothing else: not the
simulator's default, which follows the settings file (`mapgen.sim.server_settings`), so a new default moves no
comparison. `recorded` is the one way to take them::

    rec = recorded(trace["settings"]["cvars"])
    Level2Config(..., stock_settings=rec.stock, settings=rec.game)

It stops with `RecordedSettingsError` when the recording lacks a bot setting that the simulator plays, or has one
that the comparison would not apply. The known ones that it does not apply are in `not_applied`; print them beside
the result.

Not taken from a recording: the counterattack switches and lengths, which the server's plugin sets anew at each
capture. A comparison takes the counterattacks from the recording's events.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Final

from mapgen.sim import foliage, jaxstock, server_settings, sight
from mapgen.sim.settings import GameSettings

# The part of `ins_bot_radio_range` that reaches a bot without sight of the sender: the setting `share_unseen`.
_BLOCKED: Final = "ins_bot_radio_range_blocked_fraction"
# Cvars that the simulator holds as a constant: a recording must have this value.
HELD: Final[dict[str, float]] = {
    "ins_bot_difficulty": 1.0,
    "bot_vis_fov_attack_base": sight.ATTACK_CONE,
    "bot_vis_fov_idle_base": sight.IDLE_CONE,
    "bot_vis_foliage_threshold": foliage.BOT_RANGE,
    "ins_bot_rpg_grace_time": jaxstock.ROCKET_GRACE,
    "ins_bot_max_grenade_range": jaxstock.THROW_RANGE,
}
# Cvars that change nothing in a comparison: the game reads them nowhere, they are factors of other difficulties,
# damage of a single-player game, or the number of bots and the lines of other modes.
_NO_EFFECT: Final = re.compile(
    r"_(easy|hard|impossible)$|^bot_damage$|^ins_bot_(count_\w+|change_difficulty|(min|max)_setup_gate_\w+)$"
)
# Cvars that the game reads and the simulator does not play, whatever their value: what a comparison leaves open.
NOT_APPLIED: Final = (
    "bot_attackdelay_frac_outsidefov",
    "bot_silhouette_range_movement",
    "ins_bot_enemy_seen_notify_distance",
    "ins_bot_retreat_to_cover_range",
    "ins_bot_rpg_player_cluster_bloat",
)


# Of `server_settings.GAME_FIELDS`, what recordings don't hold: a comparison plays the game's default and says so.
NOT_RECORDED: Final = ("mp_coop_lobbysize", "mp_spawnprotectontime")


class RecordedSettingsError(ValueError):
    """A recording's settings can't be played as they are."""


@dataclass(frozen=True)
class Recorded:
    """What a comparison with one recorded server plays."""

    stock: tuple[tuple[str, float], ...]  # every setting of `jaxstock.STOCK_SETTINGS`, for `stock_settings`
    game: GameSettings
    not_applied: tuple[tuple[str, str], ...]  # cvar and recorded value, or "not recorded"


def _number(cvars: Mapping[str, str], name: str) -> float:
    if name not in cvars:
        raise RecordedSettingsError(f"the recording has no {name}; a comparison does not fill it with a default")
    try:
        return float(str(cvars[name]).removesuffix("f"))
    except ValueError:
        raise RecordedSettingsError(f"the recording's {name} is no number: {cvars[name]!r}") from None


def _stock(cvars: Mapping[str, str]) -> tuple[tuple[str, float], ...]:
    values = {n: _number(cvars, c) for n, c in jaxstock.STOCK_CVARS.items()}
    values["share_unseen"] *= _number(cvars, _BLOCKED)
    return tuple(sorted(values.items()))


def _game(cvars: Mapping[str, str]) -> GameSettings:
    missing = sorted(
        n for n in server_settings.GAME_FIELDS if n.startswith("mp_") and n not in NOT_RECORDED and n not in cvars
    )
    if missing:
        raise RecordedSettingsError(f"the recording has no {', '.join(missing)}")
    fields = server_settings.ServerSettings(cvars, {}, "", "", {}).game_fields()
    for switch in ("counterattack_disable", "counterattack_always"):
        del fields[switch]
    return replace(GameSettings(), **fields)


def recorded(cvars: Mapping[str, str]) -> Recorded:
    """The settings of the recording with the cvars `cvars` (its ``settings.cvars``)."""
    applied = {*jaxstock.STOCK_CVARS.values(), _BLOCKED}
    for name, held in HELD.items():
        if name in cvars and _number(cvars, name) != held:
            raise RecordedSettingsError(f"the recording has {name} {cvars[name]}; the simulator plays {held:g}")
    known = server_settings.PLAYED | server_settings.NOT_PLAYED
    unapplied = sorted(
        n
        for n in cvars
        if n.startswith(("bot_", "ins_bot_"))
        and n in known
        and n not in applied
        and n not in HELD
        and n not in NOT_APPLIED
        and n not in server_settings.UNREAD_BY_THE_GAME
        and not _NO_EFFECT.search(n)
    )
    if unapplied:
        raise RecordedSettingsError(f"the comparison does not apply the recording's {', '.join(unapplied)}")
    open_ = [(n, cvars[n]) for n in NOT_APPLIED if n in cvars]
    open_ += [(n, "not recorded") for n in NOT_RECORDED if n not in cvars]
    return Recorded(_stock(cvars), _game(cvars), tuple(open_))
