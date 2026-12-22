"""Spread, pellets, the range cutoff and friendly fire on the JAX engagement model, with guns built in code."""

from __future__ import annotations

import numpy as np

from mapgen.analyze.output import dumps
from mapgen.sim.agentspec import AgentSpec
from mapgen.sim.guns import GUNS, Gun
from mapgen.sim.jaxbatch import JaxBatch, JaxEngagement
from mapgen.sim.sanity import JaxSanity, RoundFlags, flags_block
from tests.sim.jax_support import ATTACK, DEFEND, corridor_map

# Synthetic weapons: one round per tick at most, the same spread.
SHOTGUN = Gun(cycle=0.9, magazine=8, spares=8, chamber=False, tactical=2.0, empty=2.0, spread=0.2, pellets=8, rack=0.0)
RIFLE = Gun(cycle=0.5, magazine=8, spares=8, chamber=False, tactical=2.0, empty=2.0, spread=0.2, rack=0.0)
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


def _friendly_rounds(rounds: int = 1, *, start: int = 2) -> JaxBatch:
    """A shooter in area `start`, a teammate in its line of fire and an enemy behind it. Area 1 is the attackers' spawn
    zone."""
    weapon = "weapon_m14"
    agents = [AgentSpec(ATTACK, ((start,),)), AgentSpec(ATTACK, ((5,),)), AgentSpec(DEFEND, ((10,),))]
    # The teammate stays where it spawned: it has no route. It and the enemy never fire.
    engagement = JaxEngagement(
        ["rifle"] * 3, reactions=[0.1, 1e6, 1e6], guns=[GUNS[weapon]] * 3, bullet_weapons=[weapon] * 3
    )
    batch = JaxBatch(
        corridor_map(),
        agents,
        seed=5,
        rounds=rounds,
        time_limit=20.0,
        hooks=(engagement, JaxSanity()),
        ends_on_arrival=False,
    )
    batch.run()
    return batch


def test_a_teammate_in_the_line_of_fire_is_not_hurt_while_the_shooter_is_in_its_spawn_zone() -> None:
    batch = _friendly_rounds(start=1)
    health = np.asarray(batch.state["health"])[0]
    assert health[1] == 100.0
    # The rounds go on behind the teammate, with the share of their damage that a body leaves. The one magazine that the
    # shooter fires is not enough to kill with it.
    assert health[2] < 100.0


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
