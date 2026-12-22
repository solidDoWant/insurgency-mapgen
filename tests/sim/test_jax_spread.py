"""Spread, pellets, the range cutoff and friendly fire on the JAX engagement model, with guns built in code."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np

from mapgen.analyze.output import dumps
from mapgen.sim.agentspec import AgentSpec
from mapgen.sim.guns import Gun
from mapgen.sim.jaxbatch import JaxBatch, JaxEngagement
from mapgen.sim.jaxguns import cone_closeness, gun_tables, stray_chances
from mapgen.sim.sanity import JaxSanity, RoundFlags, flags_block
from tests.sim.jax_support import ATTACK, DEFEND, corridor_map

# Synthetic weapons: one round per tick at most, the same spread and friendly-fire factor.
SHOTGUN = Gun(
    cycle=0.9,
    magazine=8,
    spares=8,
    chamber=False,
    tactical=2.0,
    empty=2.0,
    spread=0.2,
    pellets=8,
    friendly=0.05,
    rack=0.0,
)
RIFLE = Gun(
    cycle=0.5, magazine=8, spares=8, chamber=False, tactical=2.0, empty=2.0, spread=0.2, friendly=0.05, rack=0.0
)
# Kills its target with every round it fires.
DEADLY = 1e6


def _batch(
    agents: list[AgentSpec], guns: list[Gun], scales: list[float], *, rounds: int = 1, seconds: float = 20.0
) -> JaxBatch:
    engagement = JaxEngagement(["rifle"] * len(agents), reactions=[0.1] * len(agents), rate_scales=scales, guns=guns)
    return JaxBatch(
        corridor_map(),
        agents,
        seed=5,
        rounds=rounds,
        time_limit=seconds,
        hooks=(engagement, JaxSanity()),
        ends_on_arrival=False,
    )


def _alive_after_first_shot(gun: Gun) -> list[bool]:
    """One shooter in the west and two enemies standing together in the east; who lives after its first round."""
    agents = [AgentSpec(ATTACK, ((1,),)), AgentSpec(DEFEND, ((10,),)), AgentSpec(DEFEND, ((10,),))]
    batch = _batch(agents, [gun, gun, gun], [DEADLY, 0.0, 0.0])
    for _ in range(100):
        batch.step()
        if int(np.asarray(batch.hook_state[0]["gun_shots"])[0, 0]) > 0:
            return [bool(v) for v in batch.alive[0]]
    raise AssertionError("the shooter never fired")


def test_one_shotgun_shot_can_hit_two_targets_standing_close_together() -> None:
    assert _alive_after_first_shot(SHOTGUN) == [True, False, False]


def test_one_rifle_bullet_hits_only_its_target() -> None:
    alive = _alive_after_first_shot(RIFLE)
    assert alive[0]
    assert sorted(alive[1:]) == [False, True]


def test_a_target_beyond_the_cutoff_is_never_hit() -> None:
    short = Gun(
        cycle=0.9, magazine=8, spares=8, chamber=False, tactical=2.0, empty=2.0, pellets=8, cutoff=500.0, rack=0.0
    )
    agents = [AgentSpec(ATTACK, ((1,),)), AgentSpec(DEFEND, ((10,),))]
    batch = _batch(agents, [short, short], [DEADLY, 0.0])
    fired = 0
    for _ in range(60):
        batch.step()
        fired += int(np.asarray(batch.hook_state[0]["gun_shots"])[0, 0])
    assert fired > 0
    assert bool(batch.alive[0, 1])


def _friendly_chance(gun: Gun, off_line: float = 0.0) -> float:
    """The chance that one round of `gun` hits a teammate standing between the shooter and its target."""
    positions = jnp.asarray([[0.0, 0.0, 0.0], [200.0, off_line, 0.0], [600.0, 0.0, 0.0]], jnp.float32)
    tables = gun_tables([gun, gun, gun])
    target = jnp.asarray([2, 2, 0])
    closeness = cone_closeness(positions, target, jnp.full(3, 616.0, jnp.float32), tables.spread_tan)
    _, mate = stray_chances(
        tables,
        closeness=closeness,
        rate=jnp.ones((3, 3), jnp.float32),
        exposure=jnp.ones(3, jnp.float32),
        rounds=jnp.ones(3, jnp.int32),
        enemy=jnp.zeros((3, 3), bool),
        team=jnp.asarray([ATTACK, ATTACK, DEFEND]),
    )
    return float(mate[0, 1])


def test_a_teammate_on_the_line_of_fire_can_be_hit_and_more_by_a_shotgun_than_a_rifle() -> None:
    shotgun, rifle = _friendly_chance(SHOTGUN), _friendly_chance(RIFLE)
    assert rifle > 0.0
    assert shotgun > rifle


def test_the_friendly_chance_grows_with_closeness_to_the_line_and_with_the_spread() -> None:
    assert _friendly_chance(RIFLE, off_line=20.0) < _friendly_chance(RIFLE)
    wide = Gun(
        cycle=0.5, magazine=8, spares=8, chamber=False, tactical=2.0, empty=2.0, spread=0.4, friendly=0.05, rack=0.0
    )
    assert _friendly_chance(wide, off_line=40.0) > _friendly_chance(RIFLE, off_line=40.0)


def _friendly_rounds(rounds: int = 1) -> JaxBatch:
    """A shooter, a teammate in its line of fire and an enemy it cannot hurt; the shots hit only the teammate."""
    reckless = Gun(
        cycle=0.9,
        magazine=8,
        spares=8,
        chamber=False,
        tactical=2.0,
        empty=2.0,
        spread=0.2,
        pellets=8,
        friendly=10.0,
        rack=0.0,
    )
    agents = [AgentSpec(ATTACK, ((1,),)), AgentSpec(ATTACK, ((5,),)), AgentSpec(DEFEND, ((10,),))]
    batch = _batch(agents, [reckless] * 3, [0.0, 0.0, 0.0], rounds=rounds, seconds=5.0)
    # The teammate stays where it spawned: it has no route.
    batch.run()
    return batch


def test_the_round_summary_counts_friendly_kills() -> None:
    batch = _friendly_rounds()
    assert not bool(batch.alive[0, 1])
    found = RoundFlags.of(batch.hook_state[1])
    assert found.friendly.tolist() == [1]
    block = flags_block(found)
    assert block["friendly_kills"] == {"rounds": 1, "round_ids": [0], "kills": 1}
    assert block["suspect"] is False


def test_rounds_with_spread_and_friendly_fire_give_the_same_bytes_for_the_same_seed() -> None:
    def play() -> bytes:
        batch = _friendly_rounds(rounds=4)
        state = {k: np.asarray(v).tolist() for k, v in batch.hook_state[1].items()}
        return dumps({"rounds": batch.document()["rounds"], "alive": batch.alive.tolist(), "sanity": state})

    assert play() == play()
