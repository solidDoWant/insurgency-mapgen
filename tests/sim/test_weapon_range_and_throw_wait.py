"""A bullet past the weapon's range does nothing, a throw waits after a sprint, and the underbarrel reload times are
the measured ones."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import grenadeconflicts, guns, level0env, level0weapons, weapon_timings
from mapgen.sim.agentspec import AgentSpec
from mapgen.sim.bullet_damage import HIT_GROUPS
from mapgen.sim.constants import TICK
from mapgen.sim.jaxbatch import JaxBatch, JaxEngagement
from mapgen.sim.jaxbullets import BulletHits
from mapgen.sim.jaxmotor import hit_model, landing_damage
from mapgen.sim.kits import attacker_weapons
from mapgen.sim.level0env import Level0Config, scripted_policy
from mapgen.sim.level0hook import scripted_level0
from mapgen.sim.movement import RUN_SPEED, SPRINT_SPEED
from tests.sim import parity_world as world
from tests.sim.jax_support import ATTACK, DEFEND, wide_corridor_map

GOLDEN = {
    v["name"]: v["expected"]
    for v in json.loads((Path(__file__).parents[1] / "fixtures" / "engine_golden.json").read_text("utf-8"))["values"]
    if "expected" in v
}
# The m4a1's `maxrange` in the theater the simulator's guns come from.
M4A1_RANGE = 10000.0
NO_ERROR = {
    "reaction_time": (0.0, 0.0),
    "aim_spread": (0.0, 0.0),
    "tracking_lag": (0.0, 0.0),
    "decision_noise": (0.0, 0.0),
}
GUN = guns.Gun(cycle=0.1, magazine=30, spares=2, chamber=False, tactical=1.0, empty=1.0, rack=0.0)


def test_each_gun_takes_its_own_range_from_the_theater() -> None:
    assert guns.max_range("weapon_toz") == 1500.0
    assert guns.GUNS["weapon_m4a1"].cutoff == M4A1_RANGE
    assert guns.GUNS["weapon_m590"].cutoff == 3000.0
    assert guns.GUNS["weapon_mp5"].cutoff == 8000.0
    index = level0weapons.catalogue_index("weapon_m590")
    assert float(level0weapons.catalogue().guns.cutoff[index]) == 3000.0
    # The measured pair lies on both sides of the toz's range.
    assert GOLDEN["maxrange.weapon_toz.hit_share_1400"] == 1.0
    assert GOLDEN["maxrange.weapon_toz.hit_share_1600"] == 0.0
    toz_cutoff = guns.stat_row("weapon_toz").cutoff
    assert toz_cutoff is not None
    assert 1400 < toz_cutoff < 1600


def test_the_toz_range_cutoff_matches_the_engine() -> None:
    index = level0weapons.catalogue_index("weapon_toz")
    armour = np.ones(7, np.float32)
    for distance, name in ((1400.0, "hit_share_1400"), (1600.0, "hit_share_1600")):
        lost = float(level0weapons.hit_lost(index, 1.0, "chest", distance, armour))
        assert float(lost > 0) == GOLDEN[f"maxrange.weapon_toz.{name}"]


def test_a_level_0_round_takes_health_up_to_the_range_and_none_past_it() -> None:
    reach = guns.max_range(world.SHOT_WEAPON)
    assert reach is not None
    assert world.shot_level0("none", 0.0, reach) > 0
    assert world.shot_level0("none", 0.0, reach + 1.0) == 0


@pytest.mark.parametrize("through_bodies", [False, True])
def test_a_bullet_of_levels_1_and_2_takes_health_up_to_the_range_and_none_past_it(through_bodies: bool) -> None:
    bullets = BulletHits(["weapon_m590"] * 2, [0.1] * 2, aim_spread=[0.0] * 2)

    def lost(distance: float) -> float:
        line: dict[str, Any] = {}
        if through_bodies:
            line["positions"] = jnp.asarray([[0.0, 0.0, 0.0], [distance, 0.0, 0.0]], jnp.float32)
            line["bodies"] = jnp.asarray([[False, True], [False, False]])
        taken, _, _ = bullets.tick(
            key=jax.random.key(0),
            shots=jnp.asarray([1, 0], jnp.int32),
            target=jnp.asarray([1, 0], jnp.int32),
            distance=jnp.asarray([distance, distance], jnp.float32),
            stance=jnp.zeros(2, jnp.int32),
            aim_group=jnp.full(2, HIT_GROUPS.index("chest"), jnp.int32),
            spread_tan=jnp.zeros(2),
            **line,
        )
        return float(taken[1])

    assert lost(2999.0) > 0
    assert lost(3001.0) == 0


def _duel_deaths(gun: guns.Gun | None, held: str | None = None, distance: float = 900.0) -> int:
    """The deaths in 40 rounds of 100 ticks of two riflemen who see each other down a corridor, `distance` units
    apart, under the engagement model's kill rate, with the gun row `gun` (none: no gun, they hold `held`)."""
    rows = None if gun is None else [gun, gun]
    engagement = JaxEngagement(
        ["rifle"] * 2,
        reactions=[0.1] * 2,
        rate_scales=[50.0] * 2,
        guns=rows,
        held_weapons=None if held is None else [held] * 2,
    )
    agents = [AgentSpec(ATTACK, ((1,),)), AgentSpec(DEFEND, ((10,),))]
    batch = JaxBatch(
        wide_corridor_map(distance / 9),
        agents,
        seed=3,
        rounds=40,
        time_limit=60.0,
        hooks=(engagement,),
        ends_on_arrival=False,
    )
    for _ in range(100):
        batch.step()
    return int((~np.asarray(batch.state["alive"])).sum())


def test_the_kill_rate_of_a_gun_reaches_no_further_than_its_range() -> None:
    assert _duel_deaths(replace(GUN, cutoff=None)) > 0
    # The two stand hundreds of units apart, past a range of 50 units.
    assert _duel_deaths(replace(GUN, cutoff=50.0)) == 0


def test_the_kill_rate_without_guns_uses_the_range_of_the_weapon_the_agent_holds() -> None:
    # The theater gives the toz a range of 1500 units.
    assert _duel_deaths(None, "weapon_toz", 1490.0) > 0
    assert _duel_deaths(None, "weapon_toz", 1510.0) == 0
    assert _duel_deaths(None, "weapon_m4a1", 1510.0) > 0


def test_a_level_1_world_without_guns_has_the_range_of_each_agents_weapon() -> None:
    env = world.level1_env(world.yard(), world.FLOOR_START, combat=False)
    held = attacker_weapons(2)
    assert np.asarray(env._engagement._max_range).tolist() == [guns.max_range(w) for w in held]


def test_a_level_0_round_past_the_range_is_no_hit_without_the_gun_model() -> None:
    config = Level0Config(batch=8, episode_seconds=2.0, knob_ranges=NO_ERROR, map_seeds=1, target_health=True)

    def hits(reach: float) -> int:
        state, obs = level0env.reset(jax.random.key(3), config)
        state = state._replace(hit_model=state.hit_model._replace(max_ranges=jnp.asarray([reach], jnp.float32)))
        total = 0
        for k in range(20):
            result = level0env.step(state, scripted_policy(obs, jax.random.key(k)))
            state, obs = result.state, result.observation
            total += int(np.asarray(result.info.hit).sum())
        return total

    assert hits(np.inf) > 0
    assert hits(-1.0) == 0


def test_a_level_0_round_past_the_range_of_another_weapon_takes_nothing() -> None:
    model = hit_model("weapon_m590")
    assert float(landing_damage(model, 0.0, 0.0, 3000.0)[1]) > 0
    assert float(landing_damage(model, 0.0, 0.0, 3001.0)[1]) == 0


def test_the_damage_a_level_0_bot_reads_of_its_drawn_weapon_is_zero_past_its_range() -> None:
    index = level0weapons.catalogue_index("weapon_m590")
    armour = np.ones(7, np.float32)
    assert float(level0weapons.hit_lost(index, 1.0, "chest", 3000.0, armour)) > 0
    assert float(level0weapons.hit_lost(index, 1.0, "chest", 3001.0, armour)) == 0


def _hits_and_health_lost(cutoff: float | None, *, health: bool) -> tuple[int, float]:
    """The hits and the health a level-0 learner took from its targets in 40 steps with a gun of range `cutoff`."""
    config = Level0Config(
        batch=8,
        episode_seconds=4.0,
        knob_ranges=NO_ERROR,
        guns="full",
        gun=replace(GUN, cutoff=cutoff),
        map_seeds=1,
        target_health=health,
    )
    state, obs = level0env.reset(jax.random.key(3), config)
    hits, lost = 0, 0.0
    for k in range(40):
        result = level0env.step(state, scripted_policy(obs, jax.random.key(k)))
        state, obs = result.state, result.observation
        hits += int(np.asarray(result.info.hit).sum())
        if health:
            lost = float((100.0 - np.asarray(state.target_health)).sum())
    return hits, lost


@pytest.mark.parametrize("health", [False, True])
def test_a_level_0_episode_counts_no_hit_past_the_guns_range(health: bool) -> None:
    hits, lost = _hits_and_health_lost(None, health=health)
    assert hits > 0
    assert (lost > 0) == health
    # No distance is within a range below 0; the bots can walk through each other, so a short range is not enough.
    assert _hits_and_health_lost(-1.0, health=health) == (0, 0.0)


def test_the_level_0_target_does_no_damage_past_its_guns_range() -> None:
    def taken(cutoff: float | None) -> float:
        config = Level0Config(
            batch=8,
            episode_seconds=4.0,
            guns="full",
            gun=replace(guns.GUNS["weapon_m4a1"], cutoff=cutoff),
            map_seeds=2,
            falling=True,
            target_fires=True,
        )
        state, obs = level0env.reset(jax.random.key(3), config)
        total = 0.0
        for k in range(40):
            result = level0env.step(state, scripted_policy(obs, jax.random.key(k)))
            state, obs = result.state, result.observation
            total += float(np.asarray(result.info.taken).sum())
        return total

    assert taken(None) > 0
    assert taken(-1.0) == 0


def test_a_throw_ordered_right_after_a_sprint_leaves_only_after_the_wait() -> None:
    sprint = grenadeconflicts._order(has_move_point=True, move_point=grenadeconflicts.MOVE_POINT, speed=SPRINT_SPEED)
    throw = grenadeconflicts._throw(has_move_point=True, move_point=grenadeconflicts.MOVE_POINT, speed=RUN_SPEED)
    # The bot sprints for two steps; its sprint time still reads at the first step that orders a run.
    turns = [(sprint, {}), (sprint, {"sprint_time": 0.1}), (throw, {"sprint_time": 0.2})]
    turns += [(throw, {}) for _ in range(20)]
    played = grenadeconflicts.play(scripted_level0, turns)
    released = 2  # the step the sprint key is up
    pressed = next(i for i, (intents, _) in enumerate(played) if int(intents.throw_kind) >= 0)
    after = (pressed - released) * TICK
    # Refused at the measured refusal, taken at the measured acceptance.
    assert after > GOLDEN["sprint_release_throw.refused_seconds"]
    assert after == pytest.approx(0.2)


@pytest.mark.parametrize(
    ("golden", "launcher", "host"),
    [
        ("weapon_m4a1", "weapon_m203_he", "weapon_m4a1"),
        ("weapon_m16a4", "weapon_m203_he", "weapon_m16a4"),
        ("weapon_akm", "weapon_gp25_he", "weapon_akm"),
        ("weapon_enfield", "weapon_rifle_grenade", "weapon_enfield"),
    ],
)
def test_the_underbarrel_reload_times_match_the_engine(golden: str, launcher: str, host: str) -> None:
    ours = weapon_timings.load_underbarrel()[launcher][host]["empty"]
    assert ours == pytest.approx(GOLDEN[f"underbarrel_reload.{golden}.seconds"], abs=1 / 64)
