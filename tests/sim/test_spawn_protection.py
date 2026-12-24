"""A Security player in its spawn zone cannot be hurt by other players for 30 s after a spawn."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim.agentspec import AgentSpec
from mapgen.sim.bullet_damage import HIT_GROUPS
from mapgen.sim.constants import TICK
from mapgen.sim.explosive_use import ExplosiveCommand, ExplosiveFeatures
from mapgen.sim.guns import GUNS
from mapgen.sim.jaxbatch import JaxBatch, JaxEngagement
from mapgen.sim.jaxexplosives import JaxExplosives
from mapgen.sim.jaxprotection import JaxSpawnProtection
from mapgen.sim.level2env import Level2Env
from mapgen.sim.settings import ROUND_SERVER
from tests.sim.jax_support import ATTACK, DEFEND, corridor_map
from tests.sim.test_explosive_use import _tables
from tests.sim.test_friendly_damage import BURST, FRAG_FUSE, _agents, _ring, _with_spawns
from tests.sim.test_level1env import _env
from tests.sim.test_level2env import CONFIG, _sim

WEAPON = "weapon_m4a1"
ROUNDS = 24
SECURITY, INSURGENT = 0, 1
NEVER = -1


class _Fires:
    """Stands in for the gun of agent 0: it fires one bullet at the tick ``at`` of its round, and no other."""

    def trace_key(self) -> tuple[()]:
        return ()

    def setup(self, batch: JaxBatch) -> dict[str, Any]:
        return {"at": np.full(batch.alive.shape[0], NEVER, np.int32)}

    def tick(self, batch: Any, core: Any, own: Any, *, sight: Any, key: Any, tick: Any) -> tuple[Any, Any]:
        return {**core, "shots_fired": core["shots_fired"].at[SECURITY].set((tick == own["at"]).astype(jnp.int32))}, own


def _batch(shooter: int = INSURGENT, *, area: int = 1) -> JaxBatch:
    """Agent 0 (Security) in `area` of a corridor, whose area 1 is its spawn zone, and agent 1 in its own zone at the
    other end. Only `shooter` shoots."""
    engagement = JaxEngagement(
        ["rifle", "rifle"],
        reactions=[0.1 if i == shooter else 1e6 for i in range(2)],
        rate_scales=[0.0, 0.0],
        guns=[GUNS[WEAPON]] * 2,
        bullet_weapons=[WEAPON] * 2,
    )
    batch = JaxBatch(
        corridor_map(),
        [AgentSpec(ATTACK, ((area,),)), AgentSpec(DEFEND, ((10,),))],
        seed=3,
        rounds=ROUNDS,
        time_limit=60.0,
        hooks=(engagement, _Fires(), JaxSpawnProtection(ROUND_SERVER)),
        ends_on_arrival=False,
    )
    batch.hook_state[0]["aim_group"] = np.full((ROUNDS, 2), HIT_GROUPS.index("head"), np.int32)
    return batch


def _hurt(batch: JaxBatch, *, spawned_ago: float, victim: int = SECURITY, fires_after: float | None = None) -> bool:
    """Whether `victim` lost health in any round, in the 3 s that begin `spawned_ago` seconds after it spawned; with
    `fires_after`, agent 0 fires a bullet that long after its spawn."""
    own = batch.hook_state[-1]
    own["spawn_tick"] = np.full((ROUNDS, 2), batch.tick - round(spawned_ago / TICK), np.int32)
    if fires_after is not None:
        batch.hook_state[1]["at"] = np.full(ROUNDS, batch.tick + round((fires_after - spawned_ago) / TICK), np.int32)
    batch.step()  # the flag of the next tick follows the new times
    batch.state["health"] = np.full((ROUNDS, 2), 1e6, np.float32)
    for _ in range(round(3.0 / TICK)):
        batch.step()
    return bool((np.asarray(batch.state["health"])[:, victim] < 1e6).any())


def test_a_shot_hurts_only_after_the_thirty_seconds() -> None:
    # `_hurt` plays 3 s: here to 29 s after the spawn, and from 31 s on.
    assert not _hurt(_batch(), spawned_ago=26.0)
    assert _hurt(_batch(), spawned_ago=31.0)


def test_a_bullet_fired_after_the_first_five_seconds_ends_the_protection() -> None:
    assert not _hurt(_batch(), spawned_ago=2.0, fires_after=3.0)
    assert _hurt(_batch(), spawned_ago=5.0, fires_after=6.0)


def test_a_player_outside_its_zone_is_hurt() -> None:
    assert _hurt(_batch(area=2), spawned_ago=10.0)


def test_an_insurgent_in_its_zone_is_hurt() -> None:
    assert _hurt(_batch(shooter=SECURITY), spawned_ago=10.0, victim=INSURGENT)


def test_a_new_life_is_protected_again() -> None:
    batch = _batch()
    batch.state["health"] = np.full((ROUNDS, 2), 1e6, np.float32)
    batch.hook_state[-1]["ended"] = np.ones((ROUNDS, 2), bool)
    batch.step()
    assert not np.asarray(batch.state["protected"]).any()
    batch.state["respawns"] = np.asarray(batch.state["respawns"]) + 1
    batch.step()
    assert np.asarray(batch.state["protected"])[:, SECURITY].all()


def test_the_freeze_before_the_round_uses_up_part_of_the_time() -> None:
    batch = _batch()
    assert np.asarray(batch.state["protected"])[:, SECURITY].all()  # from the first tick
    batch.tick = round((ROUND_SERVER.spawn_protect_time - ROUND_SERVER.preround_time) / TICK) - 3
    batch.step()
    assert np.asarray(batch.state["protected"])[:, SECURITY].all()
    batch.step()
    assert not np.asarray(batch.state["protected"]).any()


@pytest.mark.parametrize("kind", ["frag", "fire"])
def test_only_its_own_explosive_hurts_a_protected_player(kind: str) -> None:
    def losses(thrower: int) -> tuple[Any, Any]:
        """What the protected attacker, its unprotected teammate and a defender lose, all as near to the blast, and
        who has a hit mark."""
        sim = _with_spawns(_ring(), 0, 5, 10)
        blast = JaxExplosives(
            _tables(sim),
            [{kind: 1}] * 3,
            [ExplosiveCommand(0, 1, thrower, kind, 6)],
            features=ExplosiveFeatures(frag=True, fire=True),
            fire_values=BURST,
        )
        batch = JaxBatch(
            sim,
            _agents(),
            seed=1,
            rounds=1,
            time_limit=30.0,
            hooks=(blast, JaxSpawnProtection(replace(ROUND_SERVER, preround_time=0.0))),
            ends_on_arrival=False,
        )
        batch.state["health"] = np.full((1, 3), 1000.0, np.float32)
        for _ in range(FRAG_FUSE + 2):
            batch.step()
        return 1000.0 - np.asarray(batch.state["health"])[0], np.asarray(batch.state["blast_hit_tick"])[0] >= 0

    lost, marked = losses(2)
    assert lost[SECURITY] == 0.0
    assert lost[1] > 0.0
    assert lost[1] == pytest.approx(lost[2])
    assert marked.tolist() == [False, True, True]
    assert losses(SECURITY)[0][SECURITY] == pytest.approx(lost[1])


def test_level_two_plays_the_protection_and_a_region_without_a_real_spawn_zone_does_not() -> None:
    env = Level2Env(_sim(), CONFIG, 5)
    protected = np.asarray(env.batch.state["protected"])
    assert np.array_equal(protected, np.broadcast_to(env.batch.team == env.attack_team, protected.shape))
    region = _env()
    assert "protected" not in region.batch.state
    assert not np.asarray(region.observation().own_protected).any()


def test_a_round_starts_when_the_wait_before_it_is_over() -> None:
    # A wait of 15 s, whatever the server's is.
    env = Level2Env(_sim(), replace(CONFIG, settings=replace(CONFIG.settings, preround_time=15.0)), 5)
    states = env.batch.hook_state
    clock = next(own for own in states if "deadline" in own)
    protection = next(own for own in states if "spawn_tick" in own)
    waited = round(env.settings.preround_time / TICK)
    assert waited == round(15.0 / TICK)
    assert env.batch.tick == 0
    # The players spawned at the start of the wait, and none of the round's own time has passed.
    assert (np.asarray(protection["spawn_tick"]) == -waited).all()
    assert (np.asarray(clock["deadline"]) == round(env.settings.round_time / TICK)).all()


def test_the_guns_are_racked_when_the_wait_before_the_round_is_over() -> None:
    """The first draw starts at the spawn: `CINSWeapon::DefaultDeploy` does not wait for the end of the freeze. The
    whole bot team spawns again at that end (17 of 17 round starts in the game), so its first draw starts there."""

    def first_guns(preround: float) -> tuple[Any, Any, Any, Any]:
        settings = replace(CONFIG.settings, preround_time=preround)
        env = Level2Env(_sim(), replace(CONFIG, settings=settings), 5)
        assert env.settings.preround_time == preround
        own = next(own for own in env.batch.hook_state if "gun_wait" in own)
        before = np.array(own["gun_wait"])
        env.tick()
        attacks = np.asarray(env.batch.team) == env.batch.sim_map.attacking_team
        return before, np.array(own["gun_racked"]), np.array(env.batch.state["racking"]), attacks

    rack, _, waits, attacks = first_guns(0.0)
    assert (rack > 2 * TICK).any()
    assert waits.any()
    short = float(rack[rack > 0].min()) / 2
    left = first_guns(short)[0]
    np.testing.assert_allclose(left[:, attacks], np.maximum(rack - short, 0.0)[:, attacks], atol=1e-6)
    np.testing.assert_array_equal(left[:, ~attacks], rack[:, ~attacks])
    left, racked, waits, _ = first_guns(15.0)
    assert (left[:, attacks] == 0).all()
    assert racked[:, attacks].all()
    assert not waits[:, attacks].any()
    assert (left[:, ~attacks] == rack[:, ~attacks]).all()
    assert (left[:, ~attacks] > 2 * TICK).any()
    assert waits[:, ~attacks].any()
