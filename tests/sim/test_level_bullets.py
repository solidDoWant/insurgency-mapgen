"""Rounds that a bot of level 1 or level 2 fires through the level's own step, with the level's default config."""

from __future__ import annotations

import json
import math
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import bullet_damage, bullet_hits, level0recoil
from mapgen.sim.agentspec import AgentSpec
from mapgen.sim.flash import GOLDEN_FILE
from mapgen.sim.guns import GUNS
from mapgen.sim.jaxbatch import JaxBatch, JaxEngagement
from mapgen.sim.jaxbullets import BulletHits
from tests.sim import parity_world as world
from tests.sim.jax_support import ATTACK, DEFEND, corridor_map

PUMP = "weapon_m590"
# Worked out by hand from the TUG theater: a pellet of its 4 buckshot does 35 damage at every range up to 2,000 units,
# times the ammo's chest factor (0.65) and the player's (3), rounded.
CHEST_PELLET = 68
PELLETS = 25
CLOSE = 60.0  # units, where the whole pattern of the m590 (2 degrees) lands on the chest


def _lost_to_first_round(level: str) -> float:
    """The health a player loses in the first step in which the one right in front of it hits it."""
    from mapgen.sim.level0order import to_intents  # noqa: PLC0415

    def shoot(params: Any, carry: Any, own: Any, order: Any) -> tuple[Any, Any]:
        del params, own
        # It looks along +x, straight at the other one: at this distance the aim error of a bot can miss for seconds.
        # A gun that reloads on the order fires nothing.
        ahead = jnp.zeros(2, jnp.float32)
        intents = to_intents(order)._replace(fire=jnp.bool_(True), view_change=ahead, reload=jnp.bool_(False))
        return intents, carry

    source = world.yard(sees=True)
    if level == "level1":
        env: Any = world.level1_env(source, world.FLOOR_START, shoot)
        stay = world.move_to_area(env, world.nearest_area(source, world.FLOOR_START))
    else:
        env, stay = world.level2_env(source, world.FLOOR_START, world.FLOOR_START), None
    batch = env.batch
    places = np.asarray(batch.state["positions"]).copy()
    places[:, 0] = world.FLOOR_START
    places[:, 1] = np.add(world.FLOOR_START, (CLOSE, 0.0, 0.0))
    for _ in range(60):
        batch.state["positions"] = places
        batch.state["health"] = np.full((1, 2), 1e6, np.float32)
        if stay is None:
            env.tick()
        else:
            env.step(stay)
        lost = float((1e6 - np.asarray(batch.state["health"])).max())
        if lost > 0:
            # Both levels play suppression without being asked to.
            assert np.asarray(batch.state["suppression"]).max() > 0.0
            return lost
    raise AssertionError(f"nobody of {level} hit the player in front of it")


@pytest.mark.parametrize("level", ["level1", "level2"])
def test_a_shotgun_round_at_point_blank_does_the_damage_of_many_pellets(
    level: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(f"mapgen.sim.{level}env.attacker_weapons", lambda count: [PUMP] * count)
    if level == "level2":
        monkeypatch.setattr("mapgen.sim.level2env.defender_weapons", lambda count: [PUMP] * count)
    # No hit group takes more from one pellet than the chest.
    assert _lost_to_first_round(level) > 4 * CHEST_PELLET


@pytest.mark.parametrize("level", ["level1", "level2"])
def test_one_pellet_does_the_tug_theaters_damage_at_2000_units(level: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(f"mapgen.sim.{level}env.attacker_weapons", lambda count: [PUMP] * count)
    monkeypatch.setattr(world, "SHOT_WEAPON", PUMP)
    env = (
        world.level1_env(world.yard(), world.FLOOR_START)
        if level == "level1"
        else world.level2_env(world.yard(), world.FLOOR_START, world.FLOOR_START)
    )
    assert world._shot_in(level, env, "none", 0.0, 2000.0) == CHEST_PELLET


def test_a_prone_target_can_be_hit_in_the_stomach() -> None:
    """The TUG hit map has a stomach on a prone player; the stock map has none there."""
    prone = bullet_hits.STANCES.index("prone")
    stomach = bullet_damage.HIT_GROUPS.index("stomach")
    cells = np.asarray(BulletHits(["weapon_m4a1"], [0.1]).cells)[prone]
    assert (cells == stomach).any()
    assert not (bullet_hits.committed_map("stock").cells[prone] == stomach).any()


@pytest.mark.parametrize("axis", ["yaw", "pitch"])
def test_the_spread_of_the_m4a1_is_the_one_measured_on_a_wall(axis: str) -> None:
    """The standard deviation of single shots at a wall in the game (0.089 degrees on each axis), against the spread
    that a level's bullets draw for the same gun."""
    golden = json.loads(GOLDEN_FILE.read_text(encoding="utf-8"))["values"]
    row = next(r for r in golden if r["name"] == f"aim_range_suppressed.weapon_m4a1.0.{axis}_std")
    gun = GUNS["weapon_m4a1"]
    bullets = BulletHits(["weapon_m4a1"] * 4096, [0.1] * 4096)
    size = jnp.full(4096, math.degrees(gun.spread), jnp.float32)
    turned = bullets._spread_disc(jax.random.key(0), size, jnp.full(4096, gun.spread_pitch, jnp.float32))
    spread = float(np.degrees(np.asarray(turned))[..., 0 if axis == "yaw" else 1].std())
    assert spread == pytest.approx(row["expected"], abs=row["tolerance"])


def test_a_gun_whose_two_spread_angles_differ_spreads_more_to_the_side_than_up() -> None:
    gun = GUNS["weapon_ksg"]
    turned = level0recoil.spread_disc(jax.random.key(1), jnp.full(4096, math.degrees(gun.spread)), gun.spread_pitch)
    yaw, pitch = np.abs(np.asarray(turned)).max(axis=0)
    assert (yaw, pitch) == (pytest.approx(4.2, abs=0.05), pytest.approx(1.5, abs=0.05))


def test_one_shotgun_shell_never_kills_a_second_enemy_outright() -> None:
    """Two enemies with a lot of health stand together: a shell takes at most the damage of all its pellets from both,
    so nobody dies."""
    rounds, health = 32, 1e6
    agents = [AgentSpec(ATTACK, ((1,),)), AgentSpec(DEFEND, ((10,),)), AgentSpec(DEFEND, ((10,),))]
    engagement = JaxEngagement(["rifle"] * 3, reactions=[0.1] * 3, guns=[GUNS[PUMP]] * 3, bullet_weapons=[PUMP] * 3)
    # They stand at the end of their routes, and an arrival must not end the round.
    batch = JaxBatch(
        corridor_map(), agents, seed=5, rounds=rounds, time_limit=20.0, hooks=(engagement,), ends_on_arrival=False
    )
    batch.state["health"] = np.full((rounds, 3), health, np.float32)
    fired = np.zeros(rounds)
    # The first draw of the gun takes 2.1 s.
    for _ in range(40):
        batch.step()
        fired += np.asarray(batch.hook_state[0]["gun_shots"])[:, 0]
    assert fired.min() > 0
    assert batch.alive[:, 1:].all()
    lost = health - np.asarray(batch.state["health"])[:, 1:]
    assert 0.0 < lost.sum() <= fired.sum() * PELLETS * bullet_damage.FULL_HEALTH
