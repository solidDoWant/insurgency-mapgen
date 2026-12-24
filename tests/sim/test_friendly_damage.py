"""The damage a blast or a fire does to a teammate of the thrower: the server's friendly-fire factors."""

from __future__ import annotations

import json
import math
from dataclasses import replace
from pathlib import Path
from typing import Any

import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import level1env, level2env
from mapgen.sim.agentspec import AgentSpec
from mapgen.sim.curriculum import LEVEL1
from mapgen.sim.explosive_use import FIRE, FRAG, ExplosiveCommand, ExplosiveFeatures
from mapgen.sim.fire import FireValues
from mapgen.sim.grenadeenv import BLAST_RISE, REST_HEIGHT
from mapgen.sim.jaxexplosives import JaxExplosives
from mapgen.sim.jaxmotor import STAND_EYE_HEIGHT
from mapgen.sim.level1env import Level1Env
from mapgen.sim.level1exam import sweep_plan
from mapgen.sim.level2env import LEVEL2_STAGES, Level2Config, Level2Env
from mapgen.sim.map import SimMap, SimZone
from mapgen.sim.settings import ROUND_SERVER, GameSettings
from tests.sim.jax_support import ATTACK, DEFEND, corridor_map
from tests.sim.support import new_batch
from tests.sim.test_explosive_use import _tables
from tests.sim.test_level1env import _config, _region_map, _source
from tests.sim.test_level1env import _tables as _region_tables
from tests.sim.test_live_grenades import _own, _throw

GOLDEN = json.loads((Path(__file__).parents[1] / "fixtures" / "engine_golden.json").read_text(encoding="utf-8"))
ROWS = {r["name"]: r for section in GOLDEN.values() if isinstance(section, list) for r in section if "expected" in r}
# The loss of a teammate beside an m67 differs by its class, as its gear takes some of the blast: 25 to 36 health in
# the engine-check runs. This is the class that lost the most.
MOST_LOST_BY_A_CLASS = 36.0
FRAG_FUSE = 40
# The m67's own damage and radius (the theater's `grenade_m67`).
DAMAGE, RADIUS = 160.0, 750.0
OFFSET = float(ROWS["grenade_death.weapon_m67.offset"]["expected"])
# A fire that takes 40 health at its centre once, in the first tenth of a second.
BURST = FireValues(radius=240.0, start_radius=240.0, spread_seconds=0.1, lifetime=0.1, tick_seconds=0.1, damage=40.0)
# The areas around area 6, where the grenade goes off: each centre lies OFFSET units from it.
AROUND = {5: (-1.0, 0.0), 7: (1.0, 0.0), 8: (0.0, 1.0)}
MATE = 1


def _ring() -> SimMap:
    """The corridor with areas 5, 7 and 8 moved around area 6, all at the measured offset of the m67 row."""
    sim = corridor_map()
    cx, cy, z = next(a.center for a in sim.areas if a.id == 6)
    moved = []
    for area in sim.areas:
        dx, dy = AROUND.get(area.id, (0.0, 0.0))
        if area.id not in AROUND:
            moved.append(area)
            continue
        x, y = cx + dx * OFFSET, cy + dy * OFFSET
        corners = ((x - 5, y - 5, z), (x + 5, y - 5, z), (x + 5, y + 5, z), (x - 5, y + 5, z))
        moved.append(replace(area, center=(x, y, z), corners=corners))
    return replace(sim, areas=tuple(moved))


def _with_spawns(sim: SimMap, stage: int, attackers: int, defenders: int) -> SimMap:
    """`sim` with the two spawn zones of `stage` in the areas `attackers` and `defenders`."""
    stages = list(sim.stages)
    stages[stage] = replace(
        stages[stage],
        attacker_spawn=SimZone("a", ATTACK, (), (attackers,)),
        defender_spawn=SimZone("d", DEFEND, (), (defenders,)),
    )
    return replace(sim, stages=tuple(stages))


def _agents() -> list[AgentSpec]:
    return [AgentSpec(ATTACK, ((5,),)), AgentSpec(ATTACK, ((7,),)), AgentSpec(DEFEND, ((8,),))]


def _losses(
    sim: SimMap, kind: str = "frag", *, settings: GameSettings = ROUND_SERVER, stage: int = 0, **hook_args: Any
) -> list[float]:
    """The health the thrower (area 5), its teammate (area 7) and an enemy (area 8) lose to one grenade on area 6."""
    hook = JaxExplosives(
        _tables(sim),
        [{kind: 1}, {}, {}],
        [ExplosiveCommand(0, 1, 0, kind, 6)],
        features=ExplosiveFeatures(frag=True, fire=True),
        fire_values=BURST,
        game_settings=settings,
        **hook_args,
    )
    batch = new_batch("jax", sim, _agents(), seed=1, rounds=1, time_limit=30.0, hooks=(hook,), ends_on_arrival=False)
    batch.state["stage"] = jnp.full(1, stage, jnp.int32)
    # Nobody dies, so that a loss above a full health shows too.
    batch.state["health"] = jnp.full((1, 3), 1000.0, jnp.float32)
    for _ in range(FRAG_FUSE + 2):
        batch.step()
        if (np.asarray(batch.state["health"]) < 1000.0).any():
            break
    return [1000.0 - float(v) for v in np.asarray(batch.state["health"])[0]]


# From 1 unit above the origin of the grenade, which lies 2 units up, to a standing eye.
EYE_UP = STAND_EYE_HEIGHT - REST_HEIGHT - BLAST_RISE
AWAY = math.hypot(OFFSET, EYE_UP)
FULL = DAMAGE * (1.0 - AWAY / RADIUS)


def test_a_teammate_loses_a_quarter_of_what_the_enemy_and_the_thrower_lose() -> None:
    assert _losses(_ring()) == pytest.approx([FULL, FULL / 4, FULL], abs=0.01)


def test_a_teammate_survives_the_frag_that_kills_the_enemy_and_the_thrower_beside_it() -> None:
    sim = _ring()
    hook = JaxExplosives(
        _tables(sim),
        [{"frag": 1}, {}, {}],
        [ExplosiveCommand(0, 1, 0, "frag", 6)],
        features=ExplosiveFeatures(frag=True),
    )
    batch = new_batch("jax", sim, _agents(), seed=1, rounds=1, time_limit=30.0, hooks=(hook,), ends_on_arrival=False)
    for _ in range(FRAG_FUSE + 2):
        batch.step()
    assert np.asarray(batch.alive)[0].tolist() == [False, True, False]


def test_the_teammates_loss_agrees_with_the_loss_measured_in_the_game() -> None:
    row = ROWS["grenade_death.weapon_m67.teammate_damage"]
    lost = _losses(_ring())[MATE]
    # The simulator has no gear in a blast, so its loss is at the top of the measured classes, not below them.
    assert row["expected"] < lost
    assert abs(lost - MOST_LOST_BY_A_CLASS) <= row["tolerance"]


def test_a_teammate_loses_a_quarter_of_the_fire_too() -> None:
    thrower, mate, enemy = _losses(_ring(), "fire")
    full = 40.0 * (1.0 - AWAY / 240.0)
    assert [thrower, mate, enemy] == pytest.approx([full, full / 4, full], abs=0.01)


@pytest.mark.parametrize("kind", ["frag", "fire"])
@pytest.mark.parametrize("spawn", [5, 7])
def test_a_teammate_loses_nothing_when_it_or_the_thrower_is_in_their_spawn_area(kind: str, spawn: int) -> None:
    thrower, mate, enemy = _losses(_with_spawns(_ring(), 0, spawn, 10), kind)
    assert mate == 0.0
    assert thrower == pytest.approx(enemy)
    assert enemy > 0.0


def test_an_enemy_in_its_own_spawn_area_loses_full_health() -> None:
    assert _losses(_with_spawns(_ring(), 0, 1, 8)) == pytest.approx([FULL, FULL / 4, FULL], abs=0.01)


def test_the_enemys_spawn_area_does_not_protect_a_teammate() -> None:
    assert _losses(_with_spawns(_ring(), 0, 1, 7))[MATE] == pytest.approx(FULL / 4, abs=0.01)


def test_only_the_spawn_area_of_the_stage_being_played_protects_a_teammate() -> None:
    sim = _with_spawns(_ring(), 1, 7, 10)
    assert _losses(sim, stage=0)[MATE] == pytest.approx(FULL / 4, abs=0.01)
    assert _losses(sim, stage=1)[MATE] == 0.0


@pytest.mark.parametrize("kind", ["frag", "fire"])
def test_the_two_factors_are_settings(kind: str) -> None:
    settings = replace(ROUND_SERVER, friendly_fire_damage=0.5, friendly_fire_damage_spawn_area=0.75)
    _, mate, enemy = _losses(_ring(), kind, settings=settings)
    assert mate == pytest.approx(0.5 * enemy, abs=0.01)
    _, mate, enemy = _losses(_with_spawns(_ring(), 0, 7, 10), kind, settings=settings)
    assert mate == pytest.approx(0.75 * enemy, abs=0.01)


def _centre_losses(
    env: Any, thrower: int, others: tuple[int, ...], *, area: int = 0, kind: int = FRAG, radius: float = RADIUS
) -> list[float]:
    """What a grenade of `thrower` on the env's area index `area` does to each of `others` near it, on the env's own
    hooks: the health each loses, divided by the falloff at its distance (the env's motor moves the bots a little), so
    the full damage gives the damage at the centre."""
    spot = _throw(env, thrower=thrower, target=area, kind=kind, fuse_left=1)
    own = _own(env)
    own["land_point"][:, own["command_agent"].shape[1] - env.batch.team.size + thrower] = spot
    state = env.batch.state
    # Nobody dies, so nobody respawns with full health in the tick of the blast.
    state["health"] = np.full_like(np.asarray(state["health"]), 1000.0)
    for _ in range(6):
        positions, areas = np.array(env.batch.state["positions"]), np.array(env.batch.state["area_index"])
        # On two sides of the grenade, and the thrower off both lines: a player in the way takes a part of the blast.
        positions[:, thrower], areas[:, thrower] = spot + np.array([0.0, 300.0, 0.0]), area
        for agent, side in zip(others, (OFFSET, -OFFSET), strict=True):
            positions[:, agent], areas[:, agent] = spot + np.array([side, 0.0, 0.0]), area
        env.batch.state["positions"], env.batch.state["area_index"] = positions, areas
        env.batch.step()
        lost = 1000.0 - np.asarray(env.batch.state["health"])[0]
        if (lost > 0.0).any():
            break
    # From the eye that each one has now: a bot may be on its way into a crouch, with its eye nearer to the grenade.
    away = np.linalg.norm(env.batch.eyes()[0] - spot - [0.0, 0.0, REST_HEIGHT + BLAST_RISE], axis=-1)
    return [float(lost[agent] / (1.0 - away[agent] / radius)) for agent in others]


@pytest.mark.parametrize("index", [1, 2])
@pytest.mark.parametrize("factor", [0.25, 0.5])
def test_level_1_plays_the_factor_of_its_settings_also_where_every_area_is_a_respawn_place(
    index: int, factor: float
) -> None:
    config = replace(_config(index), settings=replace(ROUND_SERVER, friendly_fire_damage=factor))
    # The settings of an episode are drawn: this one plays the factor under test.
    episode = replace(
        level1env.sample_episode(config, 3, config.learners + config.opponents_count), settings=config.settings
    )
    env = Level1Env(_region_map(), config, 3, explosive_tables=_region_tables(), episode=episode)
    # Opponent 2 throws; opponent 3 is its teammate and learner 0 its enemy.
    assert _centre_losses(env, 2, (3, 0)) == pytest.approx([factor * DAMAGE, DAMAGE], abs=0.05)


def test_level_1_burns_a_teammate_a_quarter_as_much() -> None:
    fire_stage = next(i for i, s in enumerate(LEVEL1) if s.stage.features.explosives.fire)
    config = _config(fire_stage)
    episode = replace(
        level1env.sample_episode(config, 3, config.learners + config.opponents_count), settings=ROUND_SERVER
    )
    env = Level1Env(_region_map(), config, 3, explosive_tables=_region_tables(), episode=episode)
    # A molotov first takes 100 health at its centre, inside 240 units.
    mate, enemy = _centre_losses(env, 2, (3, 0), kind=FIRE, radius=240.0)
    assert [mate, enemy] == pytest.approx([100.0 / 4, 100.0], rel=0.01)


@pytest.mark.parametrize("factor", [0.25, 0.5])
def test_level_2_plays_the_factor_of_its_settings_and_the_spawn_areas_of_the_map(factor: float) -> None:
    features = replace(LEVEL2_STAGES[1].features, explosives=ExplosiveFeatures(frag=True))
    settings = replace(ROUND_SERVER, friendly_fire_damage=factor)
    stage = replace(LEVEL2_STAGES[1], features=features)
    config = Level2Config(stage=stage, attackers=2, defenders=1, rounds=1, settings=settings)

    episode = replace(level2env.sample_episode(config, 3), settings=settings)

    first = _source().stages[0]
    assert first.attacker_spawn is not None
    assert first.defender_spawn is not None
    ids = [a.id for a in _source().areas]
    spawn = {*first.attacker_spawn.nav_areas, *first.defender_spawn.nav_areas}
    outside = next(i for i, a in enumerate(ids) if a not in spawn)
    inside = ids.index(first.attacker_spawn.nav_areas[0])
    env = Level2Env(_source(), config, 3, explosive_tables=_region_tables(), episode=episode)
    assert _centre_losses(env, 0, (1, 2), area=inside) == pytest.approx([0.0, DAMAGE], abs=0.05)
    env = Level2Env(_source(), config, 3, explosive_tables=_region_tables(), episode=episode)
    # The teammate stood in its spawn area a tick ago, and that protection would last for the tick of the blast.
    env.batch.state["protected"] = np.zeros_like(np.asarray(env.batch.state["protected"]))
    assert _centre_losses(env, 0, (1, 2), area=outside) == pytest.approx([factor * DAMAGE, DAMAGE], abs=0.05)


def test_the_level_1_exam_lists_the_teammate_factor_and_not_the_explosives_switch() -> None:
    swept, not_swept = sweep_plan(_config(1))
    assert "friendly_fire_damage" in swept
    assert "friendly_fire_explosives" not in {*swept, *not_swept}
