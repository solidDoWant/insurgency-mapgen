"""Drawn guns and their attachments against the measured values of `tests/fixtures/engine_golden.json`: the times until
a gun is ready, the switch with a sling, the pump and the pattern of a shotgun, and the kick of the view."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import level0draw, level0recoil, level0weapons, weapon_stats
from mapgen.sim.jaxguns import GunTables, gun_tables, switch_seconds

SERVER_TICK = 1 / 64
GOLDEN = {
    v["name"]: v
    for v in json.loads((Path(__file__).parent.parent / "fixtures" / "engine_golden.json").read_text())["values"]
}
DOC = weapon_stats.load()
ONES = jnp.ones(len(level0draw.FACTOR_NAMES), jnp.float32)


def _named(prefix: str) -> list[str]:
    return sorted(name for name in GOLDEN if name.startswith(prefix + "."))


def _table(weapon: str, part: str = "bare") -> GunTables:
    """The played gun with one attachment, as a table row."""
    parts = () if part == "bare" else (part,)
    table: Any = gun_tables([weapon_stats.gun(DOC, weapon_stats.configure(DOC, weapon, parts))])
    return jax.tree.map(lambda a: jnp.asarray(a)[0], table)


def _within(name: str, played: float) -> bool:
    return abs(played - GOLDEN[name]["expected"]) <= GOLDEN[name]["tolerance"]


# The part of a gun's table that each measured act plays. A gun from the floor waits its draw. The fixture also
# has a gun given by the test plugin (`give`), which no player of a round gets.
READY = {"redraw": "draw", "pickup": "draw", "resupply": "rack", "reload_seconds": "tactical"}


@pytest.mark.parametrize("name", [n for n in _named("ready_times") if n.split(".")[2] in READY])
def test_a_gun_is_ready_after_the_measured_time(name: str) -> None:
    _, weapon, act = name.split(".")
    assert _within(name, float(getattr(_table(weapon), READY[act])))


def test_a_sling_shortens_each_half_of_a_switch_to_the_measured_ticks() -> None:
    # The sling is on the m4a1. A gun with no holster or draw of its own leaves one half of the switch.
    slung, pistol = _table("weapon_m4a1", "perk_tactical_sling"), _table("weapon_m9")
    zero, racked = jnp.zeros(()), jnp.asarray(True)
    halves = {
        "weapon_m4a1.holster_ticks": (slung, pistol._replace(draw=zero)),
        "weapon_m9.draw_ticks": (slung._replace(holster=zero), pistol),
        "weapon_m9.holster_ticks": (pistol, slung._replace(draw=zero)),
        "weapon_m4a1.draw_ticks": (pistol._replace(holster=zero), slung),
    }
    assert {f"switch_sling.{half}" for half in halves} == set(_named("switch_sling"))
    for half, (out, new) in halves.items():
        assert _within(f"switch_sling.{half}", float(switch_seconds(out, new, racked=racked)) / SERVER_TICK), half


@pytest.mark.parametrize("name", _named("shotgun_kit"))
def test_a_shotgun_pumps_and_spreads_as_measured_with_its_parts(name: str) -> None:
    _, weapon, part, value = name.split(".")
    played = weapon_stats.gun(DOC, weapon_stats.configure(DOC, weapon, () if part == "bare" else (part,)))
    if value == "ticks_between_shots":
        assert played.cycle is not None
        assert _within(name, played.cycle / SERVER_TICK)
        return
    offsets = level0recoil.spread_disc(jax.random.key(0), jnp.full(4000, played.spread), played.spread_pitch)
    assert _within(name, float(jnp.degrees(jnp.std(offsets))))


def _kicks(weapon: str, part: str, crouched: bool) -> np.ndarray[Any, Any]:
    """The turn of the view (yaw, pitch) between two rounds of a burst, for many bursts of two."""
    forms = list(zip(level0weapons.catalogue_weapons(), level0weapons.catalogue_upgrades(), strict=True))
    table = level0weapons.episode_recoil(forms.index((weapon, () if part == "bare" else (part,))), ONES)

    def second(key: Any) -> Any:
        return level0recoil.kick_between(table, key, 2, crouched=crouched, deployed=False)[1]

    return np.asarray(jax.vmap(second)(jax.random.split(jax.random.key(0), 4000)))


@pytest.mark.parametrize("kit", sorted({n.rpartition(".")[0] for n in _named("view_kick_kit")}))
def test_the_view_kicks_as_far_as_measured_with_each_part_and_stance(kit: str) -> None:
    _, weapon, part, stance = kit.split(".")
    side, climb = np.abs(_kicks(weapon, part, stance == "crouch")).mean(axis=0)
    assert _within(f"{kit}.climb", float(climb)), climb
    assert _within(f"{kit}.side", float(side)), side
