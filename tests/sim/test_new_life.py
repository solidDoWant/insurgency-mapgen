"""A respawned bot starts a new life: its whole kit again and clear eyes, also when the wave brings it back in the tick
of its death."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.geometry.collision import CollisionMesh
from mapgen.sim import explosives
from mapgen.sim.agentspec import AgentSpec
from mapgen.sim.explosive_use import ExplosiveFeatures
from mapgen.sim.guns import Gun
from mapgen.sim.jaxbatch import JaxBatch, JaxCheckpointRules, JaxEngagement
from mapgen.sim.jaxdrops import GRENADE
from mapgen.sim.jaxexplosives import JaxExplosives
from mapgen.sim.jaxskills import HOLD_ANGLE, jax_skill_params, no_goals, skill_state, skills
from mapgen.sim.settings import ROUND_SERVER, TrainingWaves
from mapgen.sim.skill_params import SkillParams
from tests.sim.jax_support import ATTACK, DEFEND, corridor_map
from tests.sim.test_jax_layered import AGENTS, _obs

RIFLE = Gun(cycle=0.08, magazine=30, spares=3, chamber=True, tactical=2.0, empty=3.0, draw=0.3, rack=0.2)
PISTOL = Gun(cycle=0.2, magazine=10, spares=2, chamber=True, tactical=1.5, empty=2.0, draw=0.2, rack=0.3)
KIT = {"frag": 2, "flash": 1}
VICTIM = 1
# The places of the hooks in the batch.
NADES, GUNS = 0, 1


def _batch(*, drops: bool, ratio: float) -> JaxBatch:
    """One attacker that kills whoever it sees, two defenders that hit nothing, and defender waves at `ratio` dead."""
    sim = corridor_map()
    agents = [AgentSpec(ATTACK, ((1,),)), AgentSpec(DEFEND, ((6,),)), AgentSpec(DEFEND, ((9,),))]
    tables = explosives.build_tables(sim, CollisionMesh(np.zeros((0, 3)), np.zeros((0, 3), dtype=int)))
    waves = TrainingWaves(
        wave_dpr_defenders=ratio,
        wave_dpr_defenders_finale=ratio,
        wave_count_defenders=9,
        wave_count_defenders_per_obj=9,
    )
    hooks = (
        JaxExplosives(tables, [KIT] * 3, features=ExplosiveFeatures(frag=True, flash=True)),
        JaxEngagement(
            ["rifle"] * 3,
            # Longer than the tick after a respawn, so the bot lives through it.
            reactions=[0.4] * 3,
            rate_scales=[1e6, 0.0, 0.0],
            guns=[RIFLE] * 3,
            secondaries=[PISTOL] * 3,
            drops=drops,
        ),
        JaxCheckpointRules(sim, ROUND_SERVER, waves=waves),
    )
    return JaxBatch(sim, agents, seed=3, rounds=1, time_limit=60.0, hooks=hooks, ends_on_arrival=False)


def _use_up(batch: JaxBatch) -> None:
    """The victim has shot most of its kit, is in a reload, threw its grenades and is blind from a flash."""
    gun = batch.hook_state[GUNS]
    worn = {"clip": 3, "estimate": 3.0, "mags": 1, "kind": 1, "reload": 1.0, "racked": True, "list_clip": 0}
    if "item_kind" in gun:
        # It holds the gun of another bot, which it picked up.
        worn |= {"kit": 0, "list_kit": 0}
    for name, value in worn.items():
        gun[f"gun_{name}"][0, VICTIM] = value
    batch.hook_state[NADES]["count"][0, VICTIM] = 0
    batch.state["explosive_count"][0, VICTIM] = 0
    for name in ("blind_peak", "blind_ticks"):
        batch.state[name][0, VICTIM] = 1000 if name == "blind_ticks" else 1.0


def _life(batch: JaxBatch) -> dict[str, Any]:
    """What the victim carries and how well it sees."""
    names = ("kit", "clip", "mags", "wait", "kind", "reload", "racked", "queue", "hand", "list_kit", "list_clip")
    names += ("list_mags", "list_racked", "estimate", "list_estimate")
    gun = batch.hook_state[GUNS]
    seen = {n: np.asarray(gun[f"gun_{n}"])[0, VICTIM].tolist() for n in names if f"gun_{n}" in gun}
    seen["grenades"] = np.asarray(batch.hook_state[NADES]["count"])[0, VICTIM].tolist()
    seen["shown"] = np.asarray(batch.state["explosive_count"])[0, VICTIM].tolist()
    seen["blind"] = [float(np.asarray(batch.state[k])[0, VICTIM]) for k in ("blind_peak", "blind_ticks")]
    return seen


def _play_until(batch: JaxBatch, done: Any, limit: int = 200) -> None:
    for _ in range(limit):
        batch.step()
        if done():
            return
    raise AssertionError("the round did not get there")


@pytest.mark.parametrize("drops", [True, False])
@pytest.mark.parametrize("same_tick", [True, False])
def test_a_respawned_bot_has_the_kit_and_the_eyes_of_a_bot_that_starts_the_round(drops: bool, same_tick: bool) -> None:
    batch = _batch(drops=drops, ratio=0.2 if same_tick else 1.0)
    batch.step()
    start = _life(batch)
    _use_up(batch)
    assert _life(batch) != start
    # With the ratio at 1 the wave waits for the second defender, so the first one is dead for some ticks.
    dead = 0

    def respawned() -> bool:
        nonlocal dead
        dead += not np.asarray(batch.state["alive"])[0, VICTIM]
        return bool(np.asarray(batch.state["respawns"])[0, VICTIM] > 0)

    _play_until(batch, respawned)
    assert (dead == 0) is same_tick
    batch.step()
    assert np.asarray(batch.state["alive"])[0, VICTIM]
    assert _life(batch) == start


def test_a_dead_bots_grenades_lie_on_the_ground_and_nowhere_else() -> None:
    batch = _batch(drops=True, ratio=1.0)
    _play_until(batch, lambda: not np.asarray(batch.state["alive"])[0].all())
    who = np.flatnonzero(~np.asarray(batch.state["alive"])[0])
    assert who.size == 1, "the wave comes with the second death"
    # Its explosives hook reads the drop in the next tick.
    batch.step()
    items = batch.hook_state[GUNS]
    first = np.asarray(items["item_count"])[0][np.asarray(items["item_kind"])[0] == GRENADE][: len(KIT)]
    assert first.tolist() == list(KIT.values())
    assert np.asarray(batch.hook_state[NADES]["count"])[0, who[0]].sum() == 0


def test_a_flash_ends_with_the_death() -> None:
    batch = _batch(drops=False, ratio=1.0)
    _use_up(batch)
    _play_until(batch, lambda: not np.asarray(batch.state["alive"])[0, VICTIM])
    assert _life(batch)["blind"] == [0.0, 0.0]


def test_the_skills_forget_a_bot_that_came_back_before_the_next_decision() -> None:
    # Both bots have seen the enemy since second 0, so both may fire now; the first one began a new life since.
    obs = _obs(5.0, 9, seen_by=(0, 1))._replace(respawned=jnp.asarray([True, False]))
    goals = no_goals(2, 4)._replace(kind=jnp.full(2, HOLD_ANGLE, jnp.int32), area=jnp.ones(2, jnp.int32))
    state = skill_state(2, AGENTS, 4)
    state = state._replace(goal=goals, first_seen=jnp.zeros(2, jnp.float32))
    intents, _ = skills(obs, goals, state, jax_skill_params(SkillParams()), jax.random.key(0))
    assert np.asarray(intents.fire).tolist() == [False, True]
