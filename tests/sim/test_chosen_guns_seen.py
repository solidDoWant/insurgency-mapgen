"""A gun that joins a running round with a chosen kit is seen as one that was there from the start."""

from __future__ import annotations

from typing import Any

import jax.numpy as jnp
import numpy as np

from mapgen.sim import kit_table, weapon_stats
from mapgen.sim.agentspec import AgentSpec
from mapgen.sim.jaxbatch import JaxBatch, JaxEngagement, JaxPolicies, JaxTeam
from mapgen.sim.jaxkits import JaxKits
from mapgen.sim.kit_draw import DrawnGun, DrawnKit, Pool
from tests.sim.jax_support import ATTACK, DEFEND, corridor_map
from tests.sim.test_fire_perception import _idle

GUN = "weapon_m16a4"
ROUNDS, AGENTS = 2, 3


def _kit(*upgrades: str) -> DrawnKit:
    return DrawnKit("template_rifleman_security_coop", "security", (DrawnGun(GUN, upgrades),))


def _placed(*upgrades: str) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    """How far off (R x slots: degrees, and units) a player places the shots of a teammate 300 units away, in its sight.
    The round starts with plain guns only. The teammate's next life has the kit with `upgrades`."""
    pool = Pool.live()
    pellets = max(weapon_stats.pellets_of(pool.stats, name) for name in pool.stats["ammo"])
    lives = np.zeros((ROUNDS, AGENTS, kit_table.LIVES), np.int32)
    first = kit_table.padded(kit_table.table(pool, [_kit()], lives, np.zeros((ROUNDS, AGENTS), np.int32)), pellets)
    wardrobe = kit_table.Wardrobe(pool, first, room=4)
    kits = JaxKits(wardrobe.table, changes=True, armour_classes=kit_table.armour_classes(wardrobe.table))
    fight = JaxEngagement(["rifle"] * AGENTS, kit_table=wardrobe.table)
    sim_map = corridor_map(sight=4)
    agents = [AgentSpec(ATTACK, ((6,),)), AgentSpec(ATTACK, ((3,),)), AgentSpec(DEFEND, ((10,),))]
    team = JaxTeam(_idle, lambda players: jnp.zeros(players, jnp.float32), jnp.float32(0))
    views = JaxPolicies(sim_map, {ATTACK: team, DEFEND: team}, [3], fire_perception=True)
    batch = JaxBatch(
        sim_map, agents, seed=5, rounds=ROUNDS, time_limit=30.0, hooks=(kits, fight, views), ends_on_arrival=False
    )
    assert fight._guns is not None
    assert not np.asarray(fight._guns.tracer).any()
    # A light that comes with a chosen kit needs its fields from the start as well.
    assert "light_shows" in batch.state
    batch.step()
    (row,), _, new = wardrobe.add([_kit(*upgrades)])
    kits.refill(wardrobe.table)
    fight.refill(wardrobe.table, new)
    views.refill(fight.gun_names)
    rows, respawns = np.array(batch.hook_state[0]["rows"]), np.array(batch.state["respawns"])
    rows[:, 0], respawns[:, 0] = row, respawns[:, 0] + 1
    batch.hook_state[0]["rows"], batch.state["respawns"] = rows, respawns
    for _ in range(30):
        # Nobody dies, so the fight goes on.
        batch.state["health"] = np.full((ROUNDS, AGENTS), 100.0, np.float32)
        batch.state["alive"] = np.ones((ROUNDS, AGENTS), bool)
        batch.step()
    assert (np.asarray(batch.state["kit_row"])[:, 0] == row).all()
    own, at = batch.hook_state[2], np.asarray(batch.state["positions"])
    away = at[:, 0] - at[:, 1]
    true = np.degrees(np.arctan2(away[:, 1], away[:, 0]))[:, None]
    heard = np.asarray(own[f"perceived.heard_yaw.{ATTACK}"])[:, 1]
    distance = np.asarray(own[f"perceived.heard_distance.{ATTACK}"])[:, 1]
    off = np.abs((heard - true + 180.0) % 360.0 - 180.0)
    return off, np.abs(distance - np.linalg.norm(away, axis=1)[:, None])


def test_the_line_of_a_tracer_gun_chosen_during_a_round_is_seen() -> None:
    line, plain = _placed("ammo_tracer_m16a4"), _placed()
    for with_line, without in zip(line, plain, strict=True):
        assert np.isfinite(without).all()
        # The same draws. The gun draws a line for some of its rounds only, and those are placed better.
        assert (with_line <= without + 1e-3).all()
        assert (with_line < 0.9 * without).any()
