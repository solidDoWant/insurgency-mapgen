"""The magazines an agent keeps when it picks a gun up: those that load into the new gun, as the engine gave them."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim.guns import Gun, stat_row, takes_magazines_of
from mapgen.sim.jaxdrops import drop_on_death, no_items, pickup_taking, plain_rules
from mapgen.sim.jaxguns import gun_state, gun_tables

GOLDEN = json.loads((Path(__file__).parents[1] / "fixtures" / "engine_golden.json").read_text(encoding="utf-8"))
LOADED = {row["name"]: bool(row["expected"]) for row in GOLDEN["values"] if row["name"].startswith("ammo_pickup.")}


def _spares_after(picked: Gun, carried: Gun) -> tuple[Any, Any]:
    """The spare rows of an agent with `carried` before and after it takes `picked` from an agent that died there."""
    guns = [picked, carried]
    tables = gun_tables(guns)
    g = {k: jnp.asarray(v[0]) for k, v in gun_state(guns, tables, 1).items()}
    before = np.asarray(g["mags"])[1]
    at, view = jnp.zeros((2, 3)), jnp.asarray([[0.0, 0.0, -1.0]] * 2)
    dead, alive = jnp.asarray([True, False]), jnp.asarray([False, True])
    items, g, held = drop_on_death(no_items(), g, jnp.zeros(2, jnp.int32), at, dead)
    _, g, _, _ = pickup_taking(
        items, g, held, at, eyes=at + jnp.asarray([0.0, 0.0, 64.0]), views=view, alive=alive, want=alive,
        draw=tables.draw, rules=plain_rules(len(guns), 2, tables.fits),
    )  # fmt: skip
    assert int(g["kit"][1]) == 0
    return before, np.asarray(g["mags"])[1]


@pytest.mark.parametrize("name", sorted(LOADED))
def test_an_agent_keeps_the_magazines_that_the_engine_loads_into_the_gun_it_picks_up(name: str) -> None:
    picked, carried = name.removeprefix("ammo_pickup.").removesuffix(".loaded").split(".")
    before, after = _spares_after(stat_row(picked), stat_row(carried))
    assert before.sum() > 0
    assert after.tolist() == (before if LOADED[name] else np.zeros_like(before)).tolist()


def test_a_shotgun_takes_the_loose_shells_of_another_and_not_the_magazines_of_a_rifle() -> None:
    before, after = _spares_after(stat_row("weapon_m590"), stat_row("weapon_toz"))
    assert after.tolist() == before.tolist()
    assert not takes_magazines_of(stat_row("weapon_m590"), stat_row("weapon_m4a1"))
    assert takes_magazines_of(stat_row("weapon_mk18"), stat_row("weapon_mk18"))
